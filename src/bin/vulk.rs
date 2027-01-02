//! One local CPU or CUDA worker. Stdout is reserved for the generated continuation.
use std::{
    env,
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
    process::ExitCode,
    sync::atomic::AtomicBool,
    time::Instant,
};
use vulk::{
    cpu::CpuGenerator,
    generation::{Generation, GenerationError},
    model::{KvLayout, KvPrecision, Message, WeightPrecision},
};

const USAGE: &str = "vulk --model DIR|FILE.gguf [--prompt TEXT] [--max-new-tokens N] [--context N]\n\
    [--backend cpu|cuda] [--kv-precision fp16|int8|int8-balanced] [--weight-precision fp16|int8|int4|packed-int8|packed-int4|mixed-int4-int8] [--quant-group-size 32|64|128]\n\
Without --prompt, read one user turn per line. Use /reset to clear history or /quit to exit.\n\
Defaults: 128 new tokens, 4096 total positions, fp16, cuda if compiled and cpu otherwise.";

enum Backend {
    Cpu,
    Cuda,
}

struct Options {
    backend: Backend,
    kv_precision: KvPrecision,
    precision: WeightPrecision,
    model: PathBuf,
    prompt: Option<String>,
    context: usize,
    limit: usize,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, Box<dyn Error>> {
    let (mut model, mut prompt, mut context, mut limit) = (None, None, None, None);
    let mut kv = None;
    let (mut backend, mut precision, mut group) = (None, None, None);
    while let Some(key) = args.next() {
        if matches!(key.as_str(), "-h" | "--help") {
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--backend" if backend.is_none() => {
                backend = Some(match value.as_str() {
                    "cpu" => Backend::Cpu,
                    "cuda" => Backend::Cuda,
                    _ => return Err("expected cpu or cuda backend".into()),
                })
            }
            "--kv-precision" if kv.is_none() => kv = Some(value.parse()?),
            "--weight-precision" if precision.is_none() => precision = Some(value.parse()?),
            "--quant-group-size" if group.is_none() => group = Some(value.parse::<usize>()?),
            "--model" if model.is_none() && !value.is_empty() => model = Some(PathBuf::from(value)),
            "--prompt" if prompt.is_none() && !value.is_empty() => prompt = Some(value),
            "--max-new-tokens" if limit.is_none() => limit = Some(value.parse()?),
            "--context" if context.is_none() => context = Some(value.parse()?),
            _ => return Err(format!("unknown, duplicate or empty argument {key}").into()),
        }
    }
    let context = context.unwrap_or(KvLayout::DEFAULT_CONTEXT);
    let limit = limit.unwrap_or(128);
    if context > KvLayout::MAX_CONTEXT
        || !(1..=KvLayout::MAX_GENERATED).contains(&limit)
        || limit >= context
    {
        return Err(
            "require 0 < max-new-tokens <= 4096 and max-new-tokens < context <= 32768".into(),
        );
    }
    let mut precision: WeightPrecision = precision.unwrap_or_default();
    if let Some(group) = group {
        precision = precision.with_group(group)?;
    }
    let kv_precision: KvPrecision = kv.unwrap_or_default();
    kv_precision.check_weights(precision)?;
    Ok(Some(Options {
        kv_precision,
        backend: backend.unwrap_or(if cfg!(feature = "cuda") {
            Backend::Cuda
        } else {
            Backend::Cpu
        }),
        precision,
        model: model.ok_or("--model is required")?,
        prompt,
        context,
        limit,
    }))
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(opts) = options(env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    if opts.kv_precision != KvPrecision::Fp16 {
        eprintln!("Warning: INT8 KV storage is experimental and can reduce output quality.");
    }
    if opts.precision != WeightPrecision::Fp16 {
        eprintln!(
            "Warning: {} weights are experimental and can reduce output quality.",
            opts.precision
        );
    }
    let cancel = AtomicBool::new(false);
    match opts.backend {
        Backend::Cpu => {
            let mut worker = CpuGenerator::load_with_kv(
                &opts.model,
                opts.context,
                opts.precision,
                opts.kv_precision,
            )?;
            chat(opts.prompt, |messages, emit| {
                worker.generate(messages, opts.limit, &cancel, emit)
            })
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => {
            let plan = vulk::generation::GeneratorPlan::new(
                &opts.model,
                opts.context,
                opts.precision,
                opts.kv_precision,
            )?;
            let gpu = vulk::cuda::Cuda::new(0)?;
            let mut worker = plan.load(&gpu)?;
            chat(opts.prompt, |messages, emit| {
                worker.generate(messages, opts.limit, &cancel, emit)
            })
        }
        #[cfg(not(feature = "cuda"))]
        Backend::Cuda => Err("CUDA backend requires --features cuda".into()),
    }
}

fn chat(
    mut prompt: Option<String>,
    mut generate: impl FnMut(
        &[Message],
        &mut dyn FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError>,
) -> Result<(), Box<dyn Error>> {
    let mut history = Vec::new();
    let mut stdout = io::stdout().lock();
    let mut stdin = io::stdin().lock().lines();
    let interactive = prompt.is_none();
    loop {
        let input = if let Some(s) = prompt.take() {
            s
        } else {
            eprint!("You > ");
            let Some(line) = stdin.next() else {
                break;
            };
            let line = line?;
            match line.trim() {
                "/quit" => break,
                "/reset" => {
                    history.clear();
                    continue;
                }
                "" => continue,
                _ => line,
            }
        };
        history.push(Message::User(input));
        let mut reply = String::new();
        let start = Instant::now();
        let result = generate(&history, &mut |part| {
            stdout.write_all(part.as_bytes())?;
            stdout.flush()?;
            if interactive {
                reply.push_str(part);
            }
            Ok(())
        });
        match result {
            Ok(result) => {
                if interactive {
                    writeln!(stdout)?;
                    stdout.flush()?;
                }
                eprintln!(
                    "{:?}, {} committed IDs in {:.2?}",
                    result.finish,
                    result.request.output().len(),
                    start.elapsed()
                );
                history.push(Message::Assistant(reply));
            }
            Err(e @ GenerationError::Budget { .. }) if interactive => {
                history.pop();
                eprintln!("{e}. Use /reset to clear history.");
            }
            Err(GenerationError::Output(e)) if e.kind() == io::ErrorKind::BrokenPipe => break,
            Err(e) => return Err(e.into()),
        }
        if !interactive {
            break;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vulk: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cli_rejects_invalid_limits_before_cuda() {
        for args in [
            "",
            "--model",
            "--model m --kv-precision int4",
            "--model m --kv-precision int8-balanced --weight-precision int8",
            "--model m --kv-precision fp16 --kv-precision int8",
            "--model m --context 32769",
            "--model m --context 8192 --max-new-tokens 4097",
            "--model m --max-new-tokens 0",
            "--model m --max-new-tokens -1",
            "--model m --context 32 --max-new-tokens 32",
            "--model m --prompt one --prompt two",
            "--model m --bad x",
        ] {
            assert!(
                options(args.split_whitespace().map(str::to_owned)).is_err(),
                "{args}"
            );
        }
        let opts = options(["--model", "m"].map(str::to_owned).into_iter())
            .unwrap()
            .unwrap();
        let long = options(
            "--model m --context 32768 --max-new-tokens 4096"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!((long.context, long.limit), (32768, 4096));
        assert!(opts.prompt.is_none());
        assert_eq!((opts.context, opts.limit), (4096, 128));
    }
}
