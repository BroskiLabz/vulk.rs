//! Serve a single checkpoint from one or two CUDA devices.
use std::{
    env,
    error::Error,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    process::ExitCode,
};
use tokio::net::TcpListener;
use vulk::{
    cuda::TransferMode,
    distributed::{Parallelism, Placement, PlacementPlan},
    engine::{Deployment, EngineConfig, ExecutionOptions, Profiling, Routing, SpeculationConfig},
    model::{KvPrecision, WeightPrecision},
    server,
};

const USAGE: &str =
    "vulk-server --model DIR|FILE.gguf [--model-name NAME] [--host IP] [--port N] [--device N | --devices I,J]
    [--parallelism auto|single|data|pipeline] [--routing adaptive|round-robin|least-loaded]
    [--split-layer N] [--transfer auto|host|peer|nccl]
    [--weight-precision fp16|int8|int4|packed-int8|packed-int4|mixed-int4-int8] [--quant-group-size 32|64|128]
    [--draft-weight-precision fp16|int8|int4|packed-int8|packed-int4|mixed-int4-int8]
    [--kv-precision fp16|int8|int8-balanced] [--kv-offload off|always|auto] [--host-kv-mib N] [--pages N]
    [--context N] [--max-active N] [--max-batch-tokens N] [--max-waiting N]
    [--gap-target-ms N] [--prefill-chunk N] [--max-waiting-tokens N]
    [--execution auto|direct] [--cuda-graphs on|off] [--overlap on|off]
    [--profile off|summary|detailed]
    [--speculation off|history|model|auto] [--max-draft-tokens 1|2|4|8] [--draft-model DIR]
Defaults to 127.0.0.1 port 8000. Set VULK_API_KEY for bearer authentication.
A non-loopback listener requires an API key and a trusted TLS terminator.";

struct Options {
    dir: PathBuf,
    name: String,
    addr: SocketAddr,
    placement: Placement,
    routing: Routing,
    config: EngineConfig,
    execution: ExecutionOptions,
    speculation: SpeculationConfig,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, Box<dyn Error>> {
    let mut dir = None;
    let mut name = None;
    let mut host = IpAddr::from([127, 0, 0, 1]);
    let mut port = 8000;
    let mut placement = Placement::default();
    let mut routing = Routing::default();
    let mut devices = None;
    let mut config = EngineConfig::default();
    let mut execution = ExecutionOptions::optimized();
    let (mut precision, mut draft_precision, mut group) = (None, None, None);
    let (mut policy, mut mib) = (None, None);
    let mut kv = None;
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
            "--pages" if config.pages.is_none() => config.pages = Some(val.parse()?),
            "--kv-offload" if policy.is_none() => policy = Some(val.parse()?),
            "--host-kv-mib" if mib.is_none() => mib = Some(val.parse::<usize>()?),
            "--kv-precision" if kv.is_none() => kv = Some(val.parse()?),
            "--weight-precision" if precision.is_none() => precision = Some(val.parse()?),
            "--draft-weight-precision" if draft_precision.is_none() => {
                draft_precision = Some(val.parse()?)
            }
            "--quant-group-size" if group.is_none() => group = Some(val.parse::<usize>()?),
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
            "--device" if devices.is_none() => devices = Some(vec![val.parse()?]),
            "--devices" if devices.is_none() => {
                devices = Some(
                    val.split(',')
                        .map(str::parse)
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--parallelism" => {
                placement.parallelism = match val.as_str() {
                    "single" => Parallelism::Single,
                    "auto" => Parallelism::Auto,
                    "data" => Parallelism::Data,
                    "pipeline" => Parallelism::Pipeline,
                    _ => return Err(USAGE.into()),
                }
            }
            "--routing" => {
                routing = match val.as_str() {
                    "adaptive" => Routing::Adaptive,
                    "round-robin" => Routing::RoundRobin,
                    "least-loaded" => Routing::LeastLoaded,
                    _ => return Err(USAGE.into()),
                }
            }
            "--split-layer" => placement.split_layer = Some(val.parse()?),
            "--transfer" => {
                placement.transfer = match val.as_str() {
                    "auto" => TransferMode::Auto,
                    "host" => TransferMode::Host,
                    "peer" => TransferMode::Peer,
                    "nccl" => TransferMode::Nccl,
                    _ => return Err(USAGE.into()),
                }
            }
            "--context" => config.context = val.parse()?,
            "--max-active" => config.max_active = val.parse()?,
            "--max-batch-tokens" => config.max_positions = val.parse()?,
            "--max-waiting" => config.max_waiting = val.parse()?,
            "--max-waiting-tokens" => config.max_waiting_tokens = val.parse()?,
            "--prefill-chunk" => config.prefill_chunk = val.parse()?,
            "--gap-target-ms" => {
                config.gap_target = Some(std::time::Duration::from_millis(val.parse()?))
            }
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
    execution.offload.policy = policy.unwrap_or_default();
    execution.offload.host_bytes = mib
        .unwrap_or_default()
        .checked_mul(1 << 20)
        .ok_or("host budget overflow")?;
    execution.offload.bytes()?;
    execution.profile = profile;
    execution.kv_precision = kv.unwrap_or_default();
    execution.precision = precision.unwrap_or_default();
    execution.draft_precision = draft_precision.unwrap_or_default();
    if draft_precision.is_some() && model.is_none() {
        return Err("draft precision requires --draft-model".into());
    }
    if let Some(group) = group {
        if execution.precision == WeightPrecision::Fp16
            && execution.draft_precision == WeightPrecision::Fp16
        {
            return Err("group size requires quantized weights".into());
        }
        for p in [&mut execution.precision, &mut execution.draft_precision] {
            if *p != WeightPrecision::Fp16 {
                *p = p.with_group(group)?;
            }
        }
    }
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
    if let Some(ids) = devices {
        placement.devices = ids;
    }
    config.check()?;
    placement.check()?;
    execution.check(&speculation)?;
    Ok(Some(Options {
        speculation,
        execution,
        dir,
        name,
        addr: SocketAddr::new(host, port),
        placement,
        routing,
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
    if opts.execution.kv_precision != KvPrecision::Fp16 {
        tracing::warn!("INT8 KV storage is experimental and can reduce output quality.");
    }
    if opts.execution.precision != WeightPrecision::Fp16
        || opts.execution.draft_precision != WeightPrecision::Fp16
    {
        tracing::warn!(
            "Quantized weights are experimental. Target quantization can reduce output quality."
        );
    }
    let listener = TcpListener::bind(opts.addr).await?;
    let deployment = tokio::task::spawn_blocking(move || {
        let plan = PlacementPlan::new(
            &opts.dir,
            opts.config,
            opts.execution,
            opts.speculation,
            opts.placement,
        )?;
        tracing::info!(
            topology=?plan.topology(), replicas=?plan.devices().collect::<Vec<_>>(),
            split=?plan.split_layer(), pages=?plan.pages(), routing=?opts.routing,
            precision=%opts.execution.precision, draft_precision=%opts.execution.draft_precision,
            "placement"
        );
        Deployment::launch(plan, opts.routing)
    })
    .await??;
    let stopped = deployment.stopped();
    tracing::info!(address=%listener.local_addr()?,model=%opts.name,"ready");
    let result = server::serve(listener, deployment.client(), opts.name, key, async move {
        tokio::select! {_=signal()=>{},_=stopped=>{}}
    })
    .await;
    tokio::task::spawn_blocking(move || deployment.join()).await??;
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
    for precision in ["int4", "int8", "packed-int4", "packed-int8"] {
        let args = format!(
            "--model m --weight-precision {precision} --kv-precision int8 --execution direct --quant-group-size 128 --speculation model --draft-model d --draft-weight-precision int8"
        );
        let opts = parse(args.split_whitespace().map(str::to_owned))
            .unwrap()
            .unwrap();
        assert_eq!(opts.execution.precision.to_string(), precision);
        assert_eq!(opts.execution.draft_precision.to_string(), "int8");
        assert_eq!(opts.execution.kv_precision, KvPrecision::Int8);
        assert!(!opts.execution.fused);
    }
    for args in [
        "--model m --kv-offload always",
        "--model m --kv-offload always --host-kv-mib 18446744073709551615",
        "--model m --kv-offload auto --host-kv-mib 0",
        "--model m --kv-offload sometimes",
        "--model m --host-kv-mib 512",
        "--model m --kv-precision fp16 --kv-precision int8",
        "--model m --kv-precision int4",
        "--model m --kv-precision int8-balanced --weight-precision int8",
        "--model m --weight-precision int4 --weight-precision fp16",
        "--model m --weight-precision int8 --quant-group-size 48",
        "--model m --weight-precision bf16",
        "--model m --weight-precision int8-g64 --quant-group-size 32",
        "--model m --speculation model --draft-model d --draft-weight-precision packed-int4-g32 --quant-group-size 64",
        "--model m --draft-weight-precision int4",
        "--model m --quant-group-size 128",
        "",
        "--other x",
        "--port",
        "--model x --port 70000",
        "--model x --device -1",
        "--model x --device 0 --devices 0,1",
        "--model x --devices 0,0",
        "--model x --devices 1,",
        "--model x --devices 0,1,2",
        "--model x --devices 0,1 --parallelism foo",
        "--model x --parallelism data",
        "--model x --transfer host",
        "--model x --transfer foo",
        "--model x --split-layer 2",
        "--model x --routing unknown",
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
        "--kv-offload auto --host-kv-mib 64 --pages 256",
        "--devices 0,1 --parallelism data --routing round-robin",
        "--devices 0,1 --routing least-loaded",
        "--devices 1,0 --parallelism pipeline --split-layer 17 --transfer host",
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
            opts.placement.devices[0],
            opts.addr.port(),
            opts.config.max_active
        ),
        ("demo", 2, 0, 3)
    );
}

#[test]
fn scheduler_options() {
    let config = |args: &str| {
        parse(
            format!("--model m {args}")
                .split_whitespace()
                .map(String::from),
        )
        .map(|opts| opts.unwrap().config)
    };
    let defaults = config("").unwrap();
    assert_eq!(
        (
            defaults.gap_target,
            defaults.prefill_chunk,
            defaults.max_waiting_tokens
        ),
        (None, 128, 65536)
    );
    let cfg = config("--gap-target-ms 40 --prefill-chunk 32 --max-waiting-tokens 512").unwrap();
    assert_eq!(cfg.gap_target, Some(std::time::Duration::from_millis(40)));
    assert_eq!((cfg.prefill_chunk, cfg.max_waiting_tokens), (32, 512));
    for flag in ["--gap-target-ms", "--prefill-chunk", "--max-waiting-tokens"] {
        for bad in ["0", "-1", "18446744073709551616", "abc", ""] {
            assert!(config(&format!("{flag} {bad}")).is_err());
        }
    }
}
