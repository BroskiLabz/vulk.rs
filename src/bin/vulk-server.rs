//! Serve a single checkpoint from a dedicated CUDA owner thread.
use std::{
    env,
    error::Error,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    process::ExitCode,
};
use tokio::{net::TcpListener, sync::oneshot};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions, Profiling, SpeculationConfig},
    server,
};

const USAGE: &str =
    "vulk-server --model DIR [--model-name NAME] [--host IP] [--port N] [--device N]
    [--context N] [--max-active N] [--max-batch-tokens N] [--max-waiting N]
    [--execution auto|direct] [--cuda-graphs on|off] [--overlap on|off]
    [--profile off|summary|detailed]
    [--speculation off|history|model|auto] [--max-draft-tokens 1|2|4|8] [--draft-model DIR]
Defaults to 127.0.0.1 port 8000. Set VULK_API_KEY for bearer authentication.
A non-loopback listener requires an API key and a trusted TLS terminator.";

struct Options {
    dir: PathBuf,
    name: String,
    addr: SocketAddr,
    device: usize,
    config: EngineConfig,
    execution: ExecutionOptions,
    speculation: SpeculationConfig,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, Box<dyn Error>> {
    let mut dir = None;
    let mut name = None;
    let mut host = IpAddr::from([127, 0, 0, 1]);
    let mut port = 8000;
    let mut device = 0;
    let mut config = EngineConfig::default();
    let mut execution = ExecutionOptions::optimized();
    let mut graphs = None;
    let mut overlap = None;
    let mut strategy = None;
    let mut width = None;
    let mut model = None;
    let mut profile = Profiling::Off;
    let toggle = |s: &str| match s {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(USAGE),
    };
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        let val = args.next().ok_or(USAGE)?;
        match flag.as_str() {
            "--speculation" => strategy = Some(val),
            "--draft-model" if !val.is_empty() => model = Some(PathBuf::from(val)),
            "--max-draft-tokens" => width = Some(val.parse::<usize>()?),
            "--execution" => {
                execution = match val.as_str() {
                    "auto" => ExecutionOptions::optimized(),
                    "direct" => ExecutionOptions::default(),
                    _ => return Err(USAGE.into()),
                }
            }
            "--cuda-graphs" => graphs = Some(toggle(&val)?),
            "--overlap" => overlap = Some(toggle(&val)?),
            "--profile" => {
                profile = match val.as_str() {
                    "off" => Profiling::Off,
                    "summary" => Profiling::Summary,
                    "detailed" => Profiling::Detailed,
                    _ => return Err(USAGE.into()),
                }
            }
            "--model" => dir = Some(PathBuf::from(val)),
            "--model-name" => name = Some(val),
            "--host" => host = val.parse()?,
            "--port" => port = val.parse()?,
            "--device" => device = val.parse()?,
            "--context" => config.context = val.parse()?,
            "--max-active" => config.max_active = val.parse()?,
            "--max-batch-tokens" => config.max_positions = val.parse()?,
            "--max-waiting" => config.max_waiting = val.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    let dir = dir.ok_or(USAGE)?;
    let name = name
        .or_else(|| dir.file_name()?.to_str().map(String::from))
        .filter(|v| !v.is_empty() && v.len() <= 128 && !v.chars().any(char::is_control))
        .ok_or("invalid model name")?;
    execution.graphs = graphs.unwrap_or(execution.graphs);
    execution.overlap = overlap.unwrap_or(execution.overlap);
    execution.profile = profile;
    let speculation = match (strategy.as_deref().unwrap_or("off"), model, width) {
        ("off", None, None) => SpeculationConfig::Off,
        ("history", None, w) => SpeculationConfig::History {
            width: w.unwrap_or(4),
        },
        ("model", Some(model), w) => SpeculationConfig::Model {
            model,
            width: w.unwrap_or(4),
        },
        ("auto", model, w) => SpeculationConfig::Auto {
            model,
            width: w.unwrap_or(4),
        },
        _ => return Err(USAGE.into()),
    };
    speculation.check()?;
    Ok(Some(Options {
        speculation,
        execution,
        dir,
        name,
        addr: SocketAddr::new(host, port),
        device,
        config,
    }))
}

async fn signal() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {_=term.recv()=>{},_=tokio::signal::ctrl_c()=>{}}
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

async fn run() -> Result<(), Box<dyn Error>> {
    let Some(opts) = parse(env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    let key = env::var_os("VULK_API_KEY")
        .map(|s| s.into_string().map_err(|_| "invalid API key"))
        .transpose()?;
    if key
        .as_deref()
        .is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_graphic()))
        || (!opts.addr.ip().is_loopback() && key.is_none())
    {
        return Err("invalid or missing VULK_API_KEY".into());
    }
    let listener = TcpListener::bind(opts.addr).await?;
    let (ready, rx) = oneshot::channel();
    let (stopped, exit) = oneshot::channel();
    let worker = std::thread::Builder::new()
        .name("vulk-inference".into())
        .spawn(move || -> Result<(), String> {
            let gpu = Cuda::new(opts.device).map_err(|e| e.to_string())?;
            let mut engine = Engine::load_speculative(
                &gpu,
                &opts.dir,
                opts.config,
                opts.execution,
                opts.speculation,
            )
            .map_err(|e| e.to_string())?;
            ready
                .send(engine.client())
                .map_err(|_| "startup cancelled")?;
            let result = engine.run().map_err(|e| e.to_string());
            let _ = stopped.send(());
            result
        })?;
    let result = if let Ok(client) = rx.await {
        tracing::info!(address=%listener.local_addr()?,model=%opts.name,"ready");
        server::serve(listener, client, opts.name, key, async move {
            tokio::select! {_=signal()=>{},_=exit=>{}}
        })
        .await
    } else {
        Ok(())
    };
    worker.join().map_err(|_| "worker panicked")??;
    result?;
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vulk-server: {e}");
            ExitCode::FAILURE
        }
    }
}

#[test]
fn options_are_strict() {
    for args in [
        "",
        "--other x",
        "--port",
        "--model x --port 70000",
        "--model x --device -1",
        "--model x --execution bad",
        "--model x --cuda-graphs true",
        "--model x --overlap auto",
        "--model x --profile none",
        "--model x --speculation model",
        "--model x --speculation unknown",
        "--model x --speculation history --draft-model y",
        "--model x --speculation history --max-draft-tokens 3",
        "--model x --max-draft-tokens 1",
        "--model x --draft-model y",
    ] {
        assert!(parse(args.split_whitespace().map(String::from)).is_err());
    }
    assert!(parse(["--help".into()].into_iter()).unwrap().is_none());
    for extra in [
        "",
        "--speculation history",
        "--speculation model --draft-model d",
        "--speculation auto --draft-model d --max-draft-tokens 8",
    ] {
        assert!(
            parse(
                format!("--model m {extra}")
                    .split_whitespace()
                    .map(String::from)
            )
            .is_ok()
        );
    }
    let e = parse(
        "--model m --overlap off --execution auto --cuda-graphs off --profile summary"
            .split_whitespace()
            .map(String::from),
    )
    .unwrap()
    .unwrap()
    .execution;
    assert!(e.fused && !e.graphs && !e.overlap && e.profile == Profiling::Summary);
    let args = "--model /tmp/m --model-name demo --host 127.0.0.1 --port 0 --device 2 \
                --context 512 --max-active 3 --max-batch-tokens 5 --max-waiting 8";
    let opts = parse(args.split_whitespace().map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            opts.name.as_str(),
            opts.device,
            opts.addr.port(),
            opts.config.max_active
        ),
        ("demo", 2, 0, 3)
    );
}
