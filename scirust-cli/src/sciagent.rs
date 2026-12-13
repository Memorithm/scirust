//! SCIAGENT SLM: deterministic small language model specialised for Rust + agentic.
//! Subcommands: `ask`, `chat`, `explain`, `generate`, `info`, `attest`, `quantize`.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use scirust_sciagent::bpe::BpeTokenizer;
use scirust_sciagent::config::SciAgentConfig;
use scirust_sciagent::model::SciAgentModel;
use scirust_sciagent::quantize::QuantizedSciAgent;
use scirust_sciagent::train::checkpoint::{load_checkpoint, read_meta};

type CliResult<T> = Result<T, (u8, String)>;

fn flag_str(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

// Distinguish an omitted option from an explicit flag with no value.
fn option_value<'a>(args: &'a [String], name: &str) -> CliResult<Option<&'a str>> {
    let Some(i) = args.iter().position(|v| v == name)
    else
    {
        return Ok(None);
    };
    args.get(i + 1)
        .map(String::as_str)
        .filter(|s| !s.is_empty() && !s.starts_with("--"))
        .map(Some)
        .ok_or_else(|| (2, format!("missing value for {name}")))
}

fn positional_or_flag(args: &[String], name: &str) -> Option<String> {
    flag_str(args, name)
        .or_else(|| args.first().cloned())
        .filter(|s| !s.is_empty() && !s.starts_with("--"))
}

fn model_name(args: &[String]) -> String {
    flag_str(args, "--model").unwrap_or_else(|| String::from("debug"))
}

fn report_cli_error((code, message): (u8, String)) -> u8 {
    eprintln!("error: {message}");
    code
}

/// Load configuration and weights from an explicit checkpoint.
///
/// A newly constructed model contains random weights. Inference must therefore
/// fail closed when the checkpoint is missing, unreadable, or invalid.
fn load_required_model(args: &[String]) -> CliResult<SciAgentModel> {
    let path = flag_str(args, "--checkpoint")
        .map(PathBuf::from)
        .ok_or_else(|| {
            (
                2,
                String::from(
                    "missing required `--checkpoint PATH`; refusing to run with random weights",
                ),
            )
        })?;

    let meta = read_meta(&path).map_err(|error| {
        (
            1,
            format!(
                "cannot read checkpoint metadata from `{}`: {error}",
                path.display()
            ),
        )
    })?;

    let mut model = SciAgentModel::new(&meta.config);
    load_checkpoint(&mut model, &path).map_err(|error| {
        (
            1,
            format!("cannot load checkpoint from `{}`: {error}", path.display()),
        )
    })?;

    Ok(model)
}

fn get_config(name: &str) -> SciAgentConfig {
    match name
    {
        "debug" => SciAgentConfig::debug(),
        "350m" | "350M" => SciAgentConfig::sciagent_350m(),
        "7b" | "7B" => SciAgentConfig::sciagent_7b(),
        _ =>
        {
            eprintln!("Unknown model '{name}', using debug");
            SciAgentConfig::debug()
        },
    }
}

fn tokenize(text: &str) -> Vec<usize> {
    if let Ok(tok) = BpeTokenizer::from_embedded()
    {
        tok.encode_with_special(text, true, false)
    }
    else
    {
        text.chars().map(|c| (c as usize) % 32768).collect()
    }
}

fn detokenize(ids: &[usize]) -> String {
    if let Ok(tok) = BpeTokenizer::from_embedded()
    {
        tok.decode(ids)
    }
    else
    {
        ids.iter()
            .map(|&id| char::from_u32((id % 32768) as u32).unwrap_or('?'))
            .collect()
    }
}

fn fmt_params(n: usize) -> String {
    if n >= 1_000_000_000
    {
        format!("{:.1}B", n as f64 / 1e9)
    }
    else if n >= 1_000_000
    {
        format!("{:.1}M", n as f64 / 1e6)
    }
    else
    {
        format!("{n}")
    }
}

fn cmd_ask(model: &mut SciAgentModel, prompt: &str, max_tokens: usize) {
    let tokens = tokenize(prompt);
    let gen = scirust_sciagent::generate::Generator::new(&model.config);
    let result = gen.generate(model, &tokens, max_tokens, 42);
    let text = detokenize(&result);
    println!("{text}");
}

fn run_ask(args: &[String]) -> u8 {
    let prompt = positional_or_flag(args, "--prompt").unwrap_or_default();
    if prompt.is_empty()
    {
        eprintln!("usage: scirust sciagent ask <prompt> --checkpoint PATH");
        return 2;
    }
    let mut model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    cmd_ask(&mut model, &prompt, 512);
    0
}

fn run_chat(args: &[String]) -> u8 {
    let mut model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    let gen = scirust_sciagent::generate::Generator::new(&model.config);

    println!("SCIAGENT chat (Ctrl+D to exit)");
    let mut history: Vec<usize> = Vec::new();
    let stdin = io::stdin();
    loop
    {
        print!("> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line)
        {
            Ok(0) | Err(_) => break,
            Ok(_) =>
            {},
        }
        let line = line.trim().to_string();
        if line.is_empty()
        {
            continue;
        }
        let tokens = tokenize(&line);
        history.extend(&tokens);
        let max_seq = model.config.max_seq_len;
        let ctx = if history.len() > max_seq
        {
            &history[history.len() - max_seq..]
        }
        else
        {
            &history
        };
        let result = gen.generate(&mut model, ctx, 256, 42);
        let text = detokenize(&result);
        println!("{text}");
        history.push(result.last().copied().unwrap_or(0));
    }
    0
}

// Convert the inclusive, one-based range to (skip, take) without computing
// end + 1, which cannot represent the last possible line number.
fn line_window(range: &str) -> CliResult<(usize, usize)> {
    let invalid = || (2, String::from("expected --lines N-M with 1 <= N <= M"));
    let (start, end) = range.split_once('-').ok_or_else(invalid)?;
    let skip = start
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(invalid)?;
    let end = end.parse::<usize>().map_err(|_| invalid())?;
    if end <= skip
    {
        return Err(invalid());
    }
    Ok((skip, end - skip))
}

fn run_explain(args: &[String]) -> u8 {
    let path = positional_or_flag(args, "--path").map(PathBuf::from);
    let path = match path
    {
        Some(p) => p,
        None =>
        {
            eprintln!("usage: scirust sciagent explain <path> --checkpoint PATH [--lines N-M]");
            return 2;
        },
    };
    let window = match option_value(args, "--lines").and_then(|v| v.map(line_window).transpose())
    {
        Ok(window) => window,
        Err(error) => return report_cli_error(error),
    };
    let content = match std::fs::read_to_string(&path)
    {
        Ok(c) => c,
        Err(e) =>
        {
            eprintln!("Cannot read {:?}: {e}", path);
            return 2;
        },
    };
    let excerpt = match window
    {
        Some((skip, take)) => content
            .lines()
            .skip(skip)
            .take(take)
            .collect::<Vec<_>>()
            .join("\n"),
        None => content.chars().take(2000).collect::<String>(),
    };
    let prompt = format!("Explain this code:\n```rust\n{excerpt}\n```");
    let mut model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    cmd_ask(&mut model, &prompt, 512);
    0
}

fn run_generate(args: &[String]) -> u8 {
    let desc = positional_or_flag(args, "--desc").unwrap_or_default();
    if desc.is_empty()
    {
        eprintln!("usage: scirust sciagent generate <description> --checkpoint PATH");
        return 2;
    }
    let mut model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    cmd_ask(&mut model, &format!("Write Rust code for: {desc}"), 512);
    0
}

fn run_info(args: &[String]) -> u8 {
    let cfg = match flag_str(args, "--checkpoint").map(PathBuf::from)
    {
        Some(path) => match read_meta(&path)
        {
            Ok(meta) => meta.config,
            Err(error) =>
            {
                return report_cli_error((
                    1,
                    format!(
                        "cannot read checkpoint metadata from `{}`: {error}",
                        path.display()
                    ),
                ));
            },
        },
        None => get_config(&model_name(args)),
    };

    println!("=== SCIAGENT Model Info ===");
    println!("Name: scirust-sciagent");
    println!("Architecture: GQA + SwiGLU + RoPE + RMSNorm");
    println!("Vocab size: {}", cfg.vocab_size);
    println!("d_model: {}", cfg.d_model);
    println!("n_layers: {}", cfg.n_layers);
    println!("n_heads: {} ({} KV heads)", cfg.n_heads, cfg.n_kv_heads);
    println!("d_ff: {}", cfg.d_ff);
    println!("max_seq_len: {}", cfg.max_seq_len);
    println!("Total parameters: {}", fmt_params(cfg.total_parameters()));
    println!("Tie embeddings: {}", cfg.tie_embeddings);
    0
}

fn run_attest(args: &[String]) -> u8 {
    let model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    let cfg = model.config.clone();
    let mut inf = scirust_sciagent::inference::SciAgentInference::new(model, &cfg);
    let prompt = vec![4usize, 5, 6];
    let _out = inf.generate(&prompt, 10);
    let chain = inf.attestation.current_chain_hash();
    let ok = inf.attestation.verify();
    println!("CCOS Attestation Log");
    println!("  entries: {}", inf.attestation.len());
    println!("  chain head: {chain}");
    println!("  chain valid: {ok}");
    println!("  jsonl:");
    println!("{}", inf.attestation.to_json_lines());
    0
}

fn run_quantize(args: &[String]) -> u8 {
    let group_size = match option_value(args, "--group")
    {
        Ok(None) => 32,
        Ok(Some(value)) => match value.parse::<std::num::NonZeroU32>()
        {
            Ok(group) => group.get() as usize,
            Err(_) =>
            {
                return report_cli_error((2, String::from("expected a positive u32 for --group")));
            },
        },
        Err(error) => return report_cli_error(error),
    };
    let output = match option_value(args, "--output")
    {
        Ok(output) => output,
        Err(error) => return report_cli_error(error),
    };
    let model = match load_required_model(args)
    {
        Ok(model) => model,
        Err(error) => return report_cli_error(error),
    };
    let cfg = model.config.clone();
    let quantized = QuantizedSciAgent::from_model(&model, group_size);

    println!("INT4 Quantization — SCIAGENT");
    println!(
        "  model: {:?} (params: {})",
        (cfg.d_model, cfg.n_layers),
        fmt_params(cfg.total_parameters())
    );
    println!("  requested group size: {group_size}");
    println!(
        "  original f32 weights: {:.3} MiB",
        quantized.estimate_original_bytes() as f64 / 1_048_576.0
    );
    println!(
        "  estimated packed INT4 payload with scales: {:.3} MiB",
        quantized.total_compressed_bytes() as f64 / 1_048_576.0
    );
    println!(
        "  estimated packed ratio: {:.2}×",
        quantized.compression_ratio()
    );

    if let Some(out) = output
    {
        // save_bin also writes headers and currently uses one byte per code.
        // Its file size differs from the packed payload estimate above.
        let path = PathBuf::from(out);
        match quantized.save_bin(&path).and_then(|()| path.metadata())
        {
            Ok(meta) => println!("  saved to: {out} ({} bytes)", meta.len()),
            Err(e) => return report_cli_error((2, format!("cannot export to `{out}`: {e}"))),
        }
    }
    0
}

/// Dispatch `sciagent` subcommands.
pub fn run(args: &[String]) -> u8 {
    let sub = args.first().map(String::as_str).unwrap_or("info");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub
    {
        "ask" => run_ask(rest),
        "chat" => run_chat(rest),
        "explain" => run_explain(rest),
        "generate" => run_generate(rest),
        "info" => run_info(rest),
        "attest" => run_attest(rest),
        "quantize" => run_quantize(rest),
        _ =>
        {
            eprintln!("unknown sciagent subcommand: `{sub}`");
            eprintln!(
                "usage: scirust sciagent <ask|chat|explain|generate|info|attest|quantize> [args]"
            );
            2
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explain_lines_are_inclusive_without_overflow() {
        assert_eq!(line_window("1-1"), Ok((0, 1)));
        assert_eq!(line_window("3-8"), Ok((2, 6)));
        let last = usize::MAX;
        assert_eq!(line_window(&format!("1-{last}")), Ok((0, last)));
        assert_eq!(line_window(&format!("{last}-{last}")), Ok((last - 1, 1)));
        for bad in ["5-2", "0-2", "1-0", "1", "2-", "-4", "x-y", "1-2-3"]
        {
            assert_eq!(line_window(bad).unwrap_err().0, 2);
        }
    }

    #[test]
    fn reject_invalid_options_before_loading_weights() {
        let checkpoint = ["--checkpoint".to_owned(), "absent".to_owned()];
        for sub in ["generate", "ask", "explain"]
        {
            assert_eq!(
                run(&[sub.to_owned(), checkpoint[0].clone(), checkpoint[1].clone()]),
                2
            );
        }
        for args in [
            vec!["explain", "file", "--lines", "5-2"],
            vec!["explain", "file", "--lines"],
            vec!["quantize", "--group", "0"],
            vec!["quantize", "--group", "4294967296"],
            vec!["quantize", "--output"],
        ]
        {
            let args = args
                .into_iter()
                .map(String::from)
                .chain(checkpoint.clone())
                .collect::<Vec<_>>();
            assert_eq!(run(&args), 2);
        }
    }

    #[test]
    fn quantize_reports_failed_and_successful_writes() {
        use scirust_sciagent::train::checkpoint::{CheckpointMeta, save_checkpoint};

        let dir = std::env::temp_dir().join(format!("scirust-cli-quantize-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config = SciAgentConfig::debug();
        let model = SciAgentModel::new(&config);
        let meta = CheckpointMeta {
            step: 0,
            loss: 0.0,
            lr: 0.001,
            config,
        };
        save_checkpoint(&model, &meta, &dir).unwrap();
        let export = |path: &std::path::Path| {
            run_quantize(&[
                "--checkpoint".into(),
                dir.to_string_lossy().into_owned(),
                "--output".into(),
                path.to_string_lossy().into_owned(),
            ])
        };
        // A directory cannot be used as an output file on any target.
        assert_eq!(export(&dir), 2);
        let out = dir.join("weights.bin");
        assert_eq!(export(&out), 0);
        assert!(out.metadata().unwrap().len() > 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inference_requires_an_explicit_checkpoint() {
        let error = match load_required_model(&[])
        {
            Ok(_) => panic!("randomly initialized model must not be accepted"),
            Err(error) => error,
        };
        assert_eq!(error.0, 2);
        assert!(error.1.contains("--checkpoint PATH"));
        assert!(error.1.contains("random weights"));
    }

    #[test]
    fn invalid_checkpoint_fails_closed() {
        let args = vec![
            String::from("--checkpoint"),
            String::from("/path/that/does/not/exist"),
        ];
        let error = match load_required_model(&args)
        {
            Ok(_) => panic!("invalid checkpoint must not produce a model"),
            Err(error) => error,
        };
        assert_eq!(error.0, 1);
        assert!(error.1.contains("cannot read checkpoint metadata"));
    }

    #[test]
    fn info_does_not_require_model_weights() {
        assert_eq!(run_info(&[]), 0);
    }
}
