//! One local CUDA worker. Stdout is reserved for the generated continuation.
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
    cuda::Cuda,
    generation::{GenerationError, Generator},
    model::{KvLayout, Message},
};

const USAGE: &str = "vulk --model DIR [--prompt TEXT] [--max-new-tokens N] [--context N]\n\
Without --prompt, read one user turn per line. Use /reset to clear history or /quit to exit.\n\
Defaults: 128 new tokens, 4096 total positions.";

struct Options {
    model: PathBuf,
    prompt: Option<String>,
    context: usize,
    limit: usize,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, Box<dyn Error>> {
    let (mut model, mut prompt, mut context, mut limit) = (None, None, None, None);
    while let Some(key) = args.next() {
        if matches!(key.as_str(), "-h" | "--help") {
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--model" if model.is_none() && !value.is_empty() => model = Some(PathBuf::from(value)),
            "--prompt" if prompt.is_none() && !value.is_empty() => prompt = Some(value),
            "--max-new-tokens" if limit.is_none() => limit = Some(value.parse()?),
            "--context" if context.is_none() => context = Some(value.parse()?),
            _ => return Err(format!("unknown, duplicate or empty argument {key}").into()),
        }
    }
    let context = context.unwrap_or(KvLayout::MAX_CONTEXT);
    let limit = limit.unwrap_or(128);
    if context > KvLayout::MAX_CONTEXT || limit == 0 || limit >= context {
        return Err("require 0 < max-new-tokens < context <= 4096".into());
    }
    Ok(Some(Options {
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
    let gpu = Cuda::new(0)?;
    let mut worker = Generator::load(&gpu, &opts.model, opts.context)?;
    let mut history = Vec::new();
    let mut stdout = io::stdout().lock();
    let mut stdin = io::stdin().lock().lines();
    let mut prompt = opts.prompt;
    let interactive = prompt.is_none();
    let cancel = AtomicBool::new(false);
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
        let result = worker.generate(&history, opts.limit, &cancel, |part| {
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
            "--model m --context 4097",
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
        assert!(opts.prompt.is_none());
        assert_eq!((opts.context, opts.limit), (4096, 128));
    }
}
