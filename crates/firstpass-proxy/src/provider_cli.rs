//! `firstpass provider list | add | test`: write a `[[provider]]` block without reading the
//! reference, and find out whether the host behind it answers before a request depends on it.
//!
//! `add` prints and never writes: a TOML file with comments in it is the operator's to edit.

use std::fmt::Write as _;

use firstpass_core::config::BUILTIN_OPENAI_COMPATIBLE;
use firstpass_core::{AuthScheme, Config, Dialect, ModelRef, ProviderDef};
use serde_json::{Value, json};

/// How long `test` waits for a host.
const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Most of a model list `test` reads.
const MAX_LIST_BYTES: usize = 4 * 1024 * 1024;

/// `firstpass provider --help`.
pub const USAGE: &str = "\
firstpass provider list [--json]
    Presets `add` can print, and the providers that need no block.
firstpass provider add <preset> [--id ID] [--base-url URL] [--model NAME] [--key-env VAR]
    Print the [[provider]] and [[price]] blocks to paste into firstpass.toml.
    Writes nothing. --key-env takes the NAME of an environment variable, never a key.
firstpass provider test <name-or-url> [--json]
    Ask a host for its model list. A [[provider]] of the loaded config is sent its own
    key; a preset name or a URL is sent none. Exit 0 it answered, 1 it did not, 2 usage.
";

/// What a subcommand printed, and its exit code.
#[derive(Debug, PartialEq, Eq)]
pub struct Output {
    /// For stdout.
    pub stdout: String,
    /// For stderr.
    pub stderr: String,
    /// 0 done, 1 the probed host failed, 2 usage error.
    pub code: i32,
}

struct Preset {
    name: &'static str,
    about: &'static str,
    /// Without `/v1`: the provider appends `/v1/chat/completions` itself.
    base_url: &'static str,
    /// An example; the operator's own model name replaces it.
    model: &'static str,
    /// Hosted and billed: it needs a key, an `api-version`, and prices only the operator knows.
    azure: bool,
}

const PRESETS: &[Preset] = &[
    Preset {
        name: "ollama",
        about: "Ollama on this machine",
        base_url: "http://localhost:11434",
        model: "qwen2.5-coder:7b",
        azure: false,
    },
    Preset {
        name: "lmstudio",
        about: "LM Studio's local server",
        base_url: "http://localhost:1234",
        model: "qwen2.5-coder-7b-instruct",
        azure: false,
    },
    Preset {
        name: "vllm",
        about: "a vLLM server; the model is the name it serves",
        base_url: "http://localhost:8000",
        model: "Qwen/Qwen2.5-Coder-7B-Instruct",
        azure: false,
    },
    Preset {
        name: "llamacpp",
        about: "llama.cpp's llama-server, started with --port 8081 (Firstpass itself uses 8080)",
        base_url: "http://localhost:8081",
        model: "local",
        azure: false,
    },
    Preset {
        name: "azure",
        about: "Azure OpenAI; the model is your deployment's name",
        base_url: "https://YOUR-RESOURCE.openai.azure.com",
        model: "gpt-4.1-mini",
        azure: true,
    },
];

/// Positional arguments and the flags given with them. An unknown flag, or a value flag with no
/// value, is an error: `test --base-url X` must not quietly test something else.
struct Args<'a> {
    positional: Vec<&'a str>,
    values: Vec<(&'a str, &'a str)>,
    json: bool,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String], value_flags: &[&str], json: bool) -> Result<Self, String> {
        let mut out = Args {
            positional: Vec::new(),
            values: Vec::new(),
            json: false,
        };
        let mut it = args.iter().map(String::as_str);
        while let Some(a) = it.next() {
            if value_flags.contains(&a) {
                let v = it.next().filter(|v| !v.starts_with("--"));
                out.values
                    .push((a, v.ok_or_else(|| format!("{a} needs a value"))?));
            } else if a == "--json" && json {
                out.json = true;
            } else if a.starts_with('-') {
                return Err(format!("unknown flag {a}"));
            } else {
                out.positional.push(a);
            }
        }
        Ok(out)
    }

    fn value(&self, flag: &str) -> Option<&'a str> {
        self.values
            .iter()
            .rev()
            .find(|(f, _)| *f == flag)
            .map(|(_, v)| *v)
    }

    /// The one positional argument `what` names.
    fn only(&self, what: &str) -> Result<&'a str, String> {
        match self.positional[..] {
            [one] => Ok(one),
            [] => Err(format!("{what} is missing")),
            _ => Err(format!("expected one {what}")),
        }
    }
}

/// Run `firstpass provider <args>`. `load` reads the config; only `test` calls it, so `list` and
/// `add` work while the config is broken or absent.
pub async fn run(args: &[String], load: impl FnOnce() -> Result<Option<Config>, String>) -> Output {
    let (sub, rest) = args
        .split_first()
        .map_or(("", args), |(s, rest)| (s.as_str(), rest));
    let done = |stdout| Output {
        stdout,
        stderr: String::new(),
        code: 0,
    };
    let result = match sub {
        "list" => list(rest).map(done),
        "add" => add(rest).map(done),
        "test" => test(rest, load).await,
        "" | "--help" | "-h" => return done(USAGE.to_owned()),
        other => Err(format!("unknown subcommand {other:?}")),
    };
    result.unwrap_or_else(|e| Output {
        stdout: String::new(),
        stderr: format!("firstpass provider: {e}\n\n{USAGE}"),
        code: 2,
    })
}

fn list(args: &[String]) -> Result<String, String> {
    let args = Args::parse(args, &[], true)?;
    if !args.positional.is_empty() {
        return Err("list takes no argument".to_owned());
    }
    let vendors = [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ];
    let builtin = vendors
        .into_iter()
        .chain(BUILTIN_OPENAI_COMPATIBLE.iter().map(|(id, _, k)| (*id, *k)));
    if args.json {
        let presets: Vec<Value> = PRESETS
            .iter()
            .map(|p| json!({"name": p.name, "about": p.about, "base_url": p.base_url}))
            .collect();
        let builtin: Vec<Value> = builtin
            .map(|(id, env)| json!({"name": id, "key_env": env}))
            .collect();
        return Ok(format!(
            "{}\n",
            json!({"presets": presets, "builtin": builtin})
        ));
    }
    let mut out = String::from("Presets (firstpass provider add <name>):\n");
    for p in PRESETS {
        let _ = writeln!(out, "  {:<12}{}", p.name, p.about);
    }
    out.push_str("\nBuilt in, no [[provider]] block needed (key read from):\n");
    for (id, env) in builtin {
        let _ = writeln!(out, "  {id:<12}{env}");
    }
    Ok(out)
}

/// `v`, if it can sit inside a TOML basic string as it is.
fn plain<'a>(what: &str, v: &'a str) -> Result<&'a str, String> {
    let ok = !v.is_empty()
        && v.chars()
            .all(|c| c.is_ascii_graphic() && c != '"' && c != '\\');
    ok.then_some(v)
        .ok_or_else(|| format!("{what} must be printable ASCII with no spaces or quotes"))
}

/// A base URL with nothing in it that could be a credential.
fn base_url(v: &str) -> Result<&str, String> {
    let bad = |why: &str| Err(format!("base URL {why}"));
    let Ok(url) = reqwest::Url::parse(v) else {
        return bad("is not a URL");
    };
    if !matches!(url.scheme(), "http" | "https") {
        return bad("must start with http:// or https://");
    }
    if !url.username().is_empty() || url.password().is_some() {
        return bad("must not contain a user name or password");
    }
    if url.query().is_some() || url.fragment().is_some() {
        return bad("must not contain a query or fragment");
    }
    plain("base URL", v.trim_end_matches('/'))
}

fn add(args: &[String]) -> Result<String, String> {
    let args = Args::parse(args, &["--id", "--base-url", "--model", "--key-env"], false)?;
    let name = args.only("preset")?;
    let preset = PRESETS.iter().find(|p| p.name == name).ok_or_else(|| {
        if BUILTIN_OPENAI_COMPATIBLE
            .iter()
            .any(|(id, _, _)| *id == name)
            || matches!(name, "anthropic" | "openai")
        {
            format!("{name} is built in: use it in a ladder without a [[provider]] block")
        } else {
            format!("no preset {name:?} (see `firstpass provider list`)")
        }
    })?;
    let id = args.value("--id").unwrap_or(preset.name);
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    {
        return Err("--id may use letters, digits, `-` and `_`".to_owned());
    }
    let base = base_url(args.value("--base-url").unwrap_or(preset.base_url))?;
    if base.ends_with("/v1") {
        return Err("leave /v1 off the base URL: Firstpass appends it".to_owned());
    }
    let model = plain("--model", args.value("--model").unwrap_or(preset.model))?;
    // Only what the config parser would refuse; this names the flag instead of a rung.
    if ModelRef::parse(&format!("{id}/{model}")).is_err() || (preset.azure && model.contains('/')) {
        return Err(
            "--model must be a model name: no empty, `.` or `..` part between slashes, and \
                    no `/` in an Azure deployment"
                .to_owned(),
        );
    }
    let mut out = format!(
        "# {}. Paste into firstpass.toml, then name \"{id}/{model}\" in a ladder.\n\
         [[provider]]\n\
         id = \"{id}\"\n\
         dialect = \"openai\"\n\
         base_url = \"{base}\"\n",
        preset.about
    );
    if preset.azure {
        out.push_str("auth = \"azure_api_key\"\napi_version = \"2024-10-21\"\n");
    }
    let default_env = preset.azure.then_some("AZURE_OPENAI_API_KEY");
    if let Some(env) = args.value("--key-env").or(default_env) {
        // A pasted key would fail this too: they carry a `-`.
        let ok = |b: u8| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_';
        if env.is_empty() || !env.bytes().all(ok) {
            return Err(
                "--key-env takes the name of an environment variable (A-Z, 0-9, _), not a key"
                    .to_owned(),
            );
        }
        let _ = writeln!(out, "api_key_env = \"{env}\"");
    }
    // Azure bills per token, and a zero left in place would write $0 receipts and disarm every
    // cap, so its prices are left out: the config does not load until they are filled in.
    let prices = if preset.azure {
        "# Uncomment and fill in from your Azure price sheet. The config does not load without them.\n\
         # input_per_mtok =\n\
         # output_per_mtok =\n"
    } else {
        "input_per_mtok = 0.0    # you host it, so the receipt states $0\n\
         output_per_mtok = 0.0\n"
    };
    let _ = write!(
        out,
        "\n[[price]]   # one block for each model you put in a ladder\n\
         model = \"{id}/{model}\"\n{prices}"
    );
    Ok(out)
}

/// What `test` asks, and with which key.
struct Probe {
    url: String,
    header: Option<(&'static str, String)>,
    /// The variable `header`'s value came from.
    key_env: Option<String>,
}

impl Probe {
    fn keyless(base: &str) -> Self {
        Self {
            url: format!("{base}/v1/models"),
            header: None,
            key_env: None,
        }
    }

    /// The model list of a configured provider, with that provider's own key and no other.
    /// `Err` is why it cannot be asked.
    fn of(def: &ProviderDef) -> Result<Self, String> {
        if matches!(def.auth, AuthScheme::AwsSigv4 | AuthScheme::GcpOauth) {
            return Err(
                "cloud auth (Bedrock, Vertex) has no model list to ask for here".to_owned(),
            );
        }
        let base = def.base_url.trim_end_matches('/');
        let mut probe = Self::keyless(base);
        if def.dialect == Dialect::Gemini {
            probe.url = format!("{base}/v1beta/models");
        }
        if let Some(version) = &def.api_version {
            probe.url = format!("{base}/openai/models?api-version={version}");
        }
        let envs: Vec<&str> = def.key_envs().collect();
        if !envs.is_empty() {
            // The first key of a pool that is set, as a request would try it.
            let set = envs.iter().find_map(|env| {
                let key = std::env::var(env).ok().filter(|k| !k.is_empty())?;
                Some((*env, key))
            });
            let (env, key) =
                set.ok_or_else(|| format!("{} is not set, so nothing was sent", envs.join(", ")))?;
            probe.header = Some(match def.dialect {
                _ if def.auth == AuthScheme::AzureApiKey => ("api-key", key),
                Dialect::Anthropic => ("x-api-key", key),
                Dialect::Openai => ("authorization", format!("Bearer {key}")),
                Dialect::Gemini => ("x-goog-api-key", key),
            });
            probe.key_env = Some(env.to_owned());
        }
        Ok(probe)
    }

    /// `(status, model count)`, or the status (if any) and what went wrong.
    async fn send(&self) -> (Option<u16>, Result<usize, String>) {
        // The provider client's own builder: no redirects, so a key cannot follow one elsewhere.
        let client = crate::upstream::client_builder()
            .timeout(PROBE_TIMEOUT)
            .build();
        let client = match client {
            Ok(c) => c,
            Err(e) => return (None, Err(e.to_string())),
        };
        let mut request = client
            .get(&self.url)
            .header("anthropic-version", "2023-06-01");
        if let Some((name, value)) = &self.header {
            request = request.header(*name, value);
        }
        let response = match request.send().await {
            Ok(r) => r,
            Err(e) if e.is_timeout() => return (None, Err("no answer in 10 s".to_owned())),
            Err(e) if e.is_connect() => return (None, Err("could not connect".to_owned())),
            Err(e) => return (None, Err(e.without_url().to_string())),
        };
        let status = response.status().as_u16();
        let why = match status {
            200 => None,
            401 | 403 if self.header.is_none() => Some(
                "it answered, but wants a key; put it in a [[provider]] block with api_key_env \
                 and test that name",
            ),
            401 | 403 => Some("it refused this provider's key"),
            404 if self.url.contains("/v1/v1/") => {
                Some("not found; leave /v1 off the base URL, Firstpass appends it")
            }
            _ => Some("it did not return a model list"),
        };
        if let Some(why) = why {
            return (Some(status), Err(why.to_owned()));
        }
        let body = match crate::upstream::read_bounded(response, MAX_LIST_BYTES).await {
            Ok(b) => b,
            Err(e) => return (Some(status), Err(e.to_string())),
        };
        let list: Value = serde_json::from_slice(&body).unwrap_or_default();
        let models = ["data", "models"].iter().find_map(|k| list[*k].as_array());
        let count = models.map(Vec::len);
        (
            Some(status),
            count.ok_or_else(|| "it answered 200, but not with a model list".to_owned()),
        )
    }
}

/// `url` as it may be printed: with no user name or password.
fn shown(url: &str) -> String {
    let Ok(mut url) = reqwest::Url::parse(url) else {
        return "a base_url that is not a URL".to_owned();
    };
    // These fail only for a URL that cannot hold either.
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.to_string()
}

async fn test(
    args: &[String],
    load: impl FnOnce() -> Result<Option<Config>, String>,
) -> Result<Output, String> {
    let args = Args::parse(args, &[], true)?;
    let target = args.only("provider name or URL")?;
    // An arbitrary URL is never matched against the config, so it can never pick up a key.
    let probe = if target.contains("://") {
        Ok(Probe::keyless(base_url(target)?))
    } else {
        let config = load().map_err(|e| format!("cannot load the config: {e}"))?;
        let defs = config.map(|c| c.providers).unwrap_or_default();
        // Azure's preset address is a placeholder: there is nothing to ask until it is configured.
        let preset = PRESETS.iter().find(|p| p.name == target && !p.azure);
        // The last block with an id is the one requests use.
        match (defs.iter().rev().find(|d| d.id == target), preset) {
            (Some(def), _) => Probe::of(def),
            (None, Some(p)) => Ok(Probe::keyless(p.base_url)),
            (None, None) => {
                return Err(format!(
                    "{target:?} is not a [[provider]] in the loaded config, a local preset or a URL \
                     (`firstpass doctor` checks the built-in providers' keys)"
                ));
            }
        }
    };
    let url = probe.as_ref().ok().map(|p| shown(&p.url));
    let key_env = probe.as_ref().ok().and_then(|p| p.key_env.clone());
    let (status, result) = match probe {
        Ok(p) => p.send().await,
        Err(e) => (None, Err(e)),
    };
    let code = i32::from(result.is_err());
    let stdout = if args.json {
        let report = json!({
            "target": target, "url": url, "ok": result.is_ok(), "status": status,
            "models": result.as_ref().ok(), "key_env": key_env, "error": result.as_ref().err(),
        });
        format!("{report}\n")
    } else {
        let at = url.unwrap_or_default();
        let http = status.map_or_else(String::new, |s| format!(" (HTTP {s})"));
        match &result {
            Ok(n) => format!("ok      {target}: {n} models at {at}\n"),
            Err(e) => format!("failed  {target}: {e}{http} {at}\n"),
        }
    };
    Ok(Output {
        stdout,
        stderr: String::new(),
        code,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::breadth_tests::{Calls, app_state, post, upstream};
    use crate::loss::tests::openai_ok;

    /// A host that lists models at `/v1/models` (and Azure's path) only, and answers chat
    /// anywhere, so a doubled `/v1` shows up in the recorded path and in the probe's status.
    async fn host() -> (String, Calls) {
        upstream(|call| match call.path.as_str() {
            "/v1/models" | "/openai/models?api-version=2024-10-21" => {
                (200, json!({"data": [{"id": "a"}, {"id": "b"}]}))
            }
            p if p.contains("/models") => (404, json!({})),
            _ => (200, openai_ok()),
        })
        .await
    }

    async fn cmd(args: &[&str], config: &str) -> Output {
        let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
        run(&args, || {
            Config::parse(config).map(Some).map_err(|e| e.to_string())
        })
        .await
    }

    /// `printed`, with its scheme, host and port pointed at `mock` and its path left as printed.
    fn aim(printed: &str, mock: &str) -> String {
        let base = Config::parse(printed).unwrap().providers[0]
            .base_url
            .clone();
        let mut url = reqwest::Url::parse(&base).unwrap();
        let to = reqwest::Url::parse(mock).unwrap();
        url.set_scheme("http").unwrap();
        url.set_host(to.host_str()).unwrap();
        url.set_port(to.port()).unwrap();
        printed.replace(&base, url.as_str().trim_end_matches('/'))
    }

    /// The printed block, unedited but for the mock's address, serves a request at the path these
    /// servers listen on.
    #[tokio::test]
    async fn every_printed_preset_reaches_the_chat_path_through_the_app() {
        for preset in PRESETS {
            let (mock, calls) = host().await;
            let out = cmd(&["add", preset.name], "").await;
            assert_eq!((out.code, out.stderr.as_str()), (0, ""), "{}", preset.name);
            let printed = if preset.azure {
                // Pasted unedited it must not load, so an unpriced paid provider cannot serve.
                let e = Config::parse(&out.stdout).unwrap_err().to_string();
                assert!(e.contains("input_per_mtok"), "{e}");
                out.stdout
                    .replace("# input_per_mtok =", "input_per_mtok = 1.0")
                    .replace("# output_per_mtok =", "output_per_mtok = 1.0")
                    // Cargo sets this variable for every test process.
                    .replace("AZURE_OPENAI_API_KEY", "CARGO_PKG_NAME")
            } else {
                out.stdout
            };
            let block = aim(&printed, &mock);
            let rung = Config::parse(&block).unwrap().price_defs[0].model.clone();
            let (state, _rx) = app_state(&mock, &[&rung], &block);
            let caller = [("authorization", "Bearer caller")];
            let body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
            let reply = post(&state, "/v1/chat/completions", &caller, &body).await;
            assert_eq!(reply.0, 200, "{}: {}", preset.name, reply.1);
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 1, "{}", preset.name);
            let want = if preset.azure {
                "/openai/deployments/gpt-4.1-mini/chat/completions?api-version=2024-10-21"
            } else {
                "/v1/chat/completions"
            };
            assert_eq!(calls[0].path, want, "{}", preset.name);
            assert!(calls[0].header("authorization").is_none());
        }
    }

    #[tokio::test]
    async fn add_takes_flags_and_refuses_what_it_cannot_print_safely() {
        let out = cmd(
            &[
                "add",
                "vllm",
                "--id",
                "gpu",
                "--base-url",
                "https://gpu.internal:9000/",
                "--model",
                "Qwen/Qwen2.5-Coder-7B",
                "--key-env",
                "GPU_KEY",
            ],
            "",
        )
        .await;
        let config = Config::parse(&out.stdout).unwrap();
        let p = &config.providers[0];
        assert_eq!(
            (p.id.as_str(), p.base_url.as_str(), p.api_key_env.as_deref()),
            ("gpu", "https://gpu.internal:9000", Some("GPU_KEY"))
        );
        assert_eq!(config.price_defs[0].model, "gpu/Qwen/Qwen2.5-Coder-7B");

        for (args, want) in [
            (&["add"][..], "preset is missing"),
            (&["add", "nope"], "no preset"),
            (&["add", "groq"], "built in"),
            (&["add", "ollama", "vllm"], "expected one preset"),
            (
                &["add", "ollama", "--url", "http://x"],
                "unknown flag --url",
            ),
            (&["add", "ollama", "--id"], "--id needs a value"),
            (&["add", "ollama", "--id", "a/b"], "--id may use"),
            (
                &["add", "ollama", "--base-url", "http://h/v1"],
                "leave /v1 off",
            ),
            (&["add", "ollama", "--base-url", "http://u:p@h"], "password"),
            (&["add", "ollama", "--base-url", "http://h?key=k"], "query"),
            (&["add", "ollama", "--base-url", "file:///etc"], "http://"),
            (&["add", "ollama", "--model", "a\"\nb"], "--model must be"),
            (
                &["add", "vllm", "--model", "a/../m"],
                "must be a model name",
            ),
            (&["add", "azure", "--model", "a/b"], "no `/` in an Azure"),
            (&["add", "ollama", "--key-env", "sk-abc"], "not a key"),
            (&["remove"], "unknown subcommand"),
            (&["list", "--jsn"], "unknown flag"),
        ] {
            let out = cmd(args, "").await;
            assert_eq!((out.code, out.stdout.as_str()), (2, ""), "{args:?}");
            assert!(out.stderr.contains(want), "{args:?}: {}", out.stderr);
        }
    }

    #[tokio::test]
    async fn list_names_every_preset_and_builtin() {
        let text = cmd(&["list"], "").await.stdout;
        let json: Value = serde_json::from_str(&cmd(&["list", "--json"], "").await.stdout).unwrap();
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(text.contains(p.name), "{}", p.name);
            assert_eq!(json["presets"][i]["name"], p.name);
            assert_eq!(json["presets"][i]["base_url"], p.base_url);
        }
        assert_eq!(json["builtin"][1]["name"], "openai");
        assert_eq!(json["builtin"][2]["key_env"], "GROQ_API_KEY");
        assert!(text.contains("GROQ_API_KEY"));
    }

    /// The right base URL passes and the doubled one fails, in text and in JSON alike.
    #[tokio::test]
    async fn test_probes_the_path_requests_use_and_exits_non_zero_on_failure() {
        let (mock, calls) = host().await;
        let ok = cmd(&["test", &mock, "--json"], "").await;
        let report: Value = serde_json::from_str(&ok.stdout).unwrap();
        assert_eq!(ok.code, 0, "{report}");
        assert_eq!(report["ok"], true);
        assert_eq!(report["models"], 2);
        assert_eq!(report["url"], format!("{mock}/v1/models"));
        assert_eq!(calls.lock().unwrap()[0].path, "/v1/models");

        let doubled = format!("{mock}/v1");
        for json in [true, false] {
            let mut args = vec!["test", doubled.as_str()];
            args.extend(json.then_some("--json"));
            let bad = cmd(&args, "").await;
            assert_eq!(bad.code, 1, "{}", bad.stdout);
            assert!(bad.stdout.contains("404"), "{}", bad.stdout);
            assert!(bad.stdout.contains("leave /v1 off"), "{}", bad.stdout);
        }
        // Nothing listens on port 1, and a chat reply is not a model list.
        let closed = cmd(&["test", "http://127.0.0.1:1", "--json"], "").await;
        assert_eq!(closed.code, 1);
        assert!(closed.stdout.contains("could not connect"));
        for name in ["nope", "azure"] {
            assert_eq!(cmd(&["test", name], "").await.code, 2, "{name}");
        }
        assert_eq!(cmd(&["test", "--base-url", &mock], "").await.code, 2);
    }

    /// Only a `[[provider]]` of the loaded config is sent a key, and only its own. The same host
    /// given as a URL is sent none.
    #[tokio::test]
    async fn test_sends_a_key_only_to_the_configured_provider_it_belongs_to() {
        let (mock, calls) = host().await;
        let block = |id: &str, dialect: &str, line: &str| {
            format!(
                "[[provider]]\nid = \"{id}\"\ndialect = \"{dialect}\"\nbase_url = \"{mock}\"\n{line}\n"
            )
        };
        // Cargo sets this variable for every test process.
        let key = "api_key_env = \"CARGO_PKG_NAME\"";
        let config = block("own", "openai", key)
            + &block("claude", "anthropic", key)
            + &block("bare", "openai", "")
            + &block(
                "pool",
                "openai",
                "api_key_envs = [\"FIRSTPASS_TEST_UNSET_KEY\", \"CARGO_PKG_NAME\"]",
            )
            + &block(
                "azure",
                "openai",
                &format!("{key}\nauth = \"azure_api_key\"\napi_version = \"2024-10-21\""),
            )
            + &block(
                "unset",
                "openai",
                "api_key_env = \"FIRSTPASS_TEST_UNSET_KEY\"",
            );
        for (target, want) in [
            ("own", vec![("authorization", "Bearer firstpass-proxy")]),
            ("claude", vec![("x-api-key", "firstpass-proxy")]),
            ("azure", vec![("api-key", "firstpass-proxy")]),
            ("pool", vec![("authorization", "Bearer firstpass-proxy")]),
            ("bare", vec![]),
            (mock.as_str(), vec![]),
        ] {
            let out = cmd(&["test", target], &config).await;
            assert_eq!(out.code, 0, "{target}: {}", out.stdout);
            assert!(!out.stdout.contains("firstpass-proxy"), "{}", out.stdout);
            let sent = std::mem::take(&mut *calls.lock().unwrap());
            assert_eq!(sent.len(), 1, "{target}");
            assert_eq!(sent[0].credentials(), want, "{target}");
        }
        let unset = cmd(&["test", "unset", "--json"], &config).await;
        assert_eq!(unset.code, 1);
        assert!(unset.stdout.contains("FIRSTPASS_TEST_UNSET_KEY is not set"));
        assert!(calls.lock().unwrap().is_empty(), "nothing was sent");
    }

    /// A password in a configured URL is used and never shown, whether or not the probe works.
    #[tokio::test]
    async fn test_never_prints_a_password_in_a_configured_url() {
        let (mock, _calls) = host().await;
        let with_password = mock.replace("http://", "http://someone:hunter2@");
        for (url, code) in [
            (with_password.as_str(), 0),
            ("http://someone:hunter2@127.0.0.1:1", 1),
            ("http://:hunter2@127.0.0.1:1", 1),
            ("http://hunter2@127.0.0.1:1", 1),
            ("http://someone:hunter2/x@127.0.0.1:1", 1),
        ] {
            let config =
                format!("[[provider]]\nid = \"gw\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n");
            for args in [&["test", "gw"][..], &["test", "gw", "--json"]] {
                let out = cmd(args, &config).await;
                assert_eq!(out.code, code, "{url}: {}", out.stdout);
                let all = out.stdout + &out.stderr;
                assert!(
                    !all.contains("hunter2") && !all.contains("someone"),
                    "{all}"
                );
            }
        }
        // The one config error that would quote a base URL.
        let e = cmd(
            &["test", "az"],
            "[[provider]]\nid = \"az\"\ndialect = \"openai\"\nauth = \"azure_api_key\"\n\
             api_key_env = \"K\"\napi_version = \"2024-10-21\"\n\
             base_url = \"https://someone:hunter2@h/openai\"\n",
        )
        .await;
        assert!(e.stderr.contains("base_url"), "{}", e.stderr);
        assert!(!e.stderr.contains("hunter2"), "{}", e.stderr);
    }

    /// Of two blocks with one id, requests use the last: so does the probe, and so does the
    /// virtual-key check for a credential.
    #[tokio::test]
    async fn a_repeated_provider_id_means_its_last_block_everywhere() {
        let ((first, unused), (last, used)) = (host().await, host().await);
        let block = |url: &str, env: &str| {
            format!(
                "[[provider]]\nid = \"twice\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n\
                 api_key_env = \"{env}\"\n"
            )
        };
        let blocks = block(&first, "FIRSTPASS_TEST_UNSET_KEY") + &block(&last, "CARGO_PKG_NAME");
        let out = cmd(&["test", "twice"], &blocks).await;
        assert_eq!(out.code, 0, "{}", out.stdout);
        let price = "[[price]]\nmodel = \"twice/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n";
        let (state, _rx) = app_state(&last, &["twice/m"], &(blocks + price));
        let hi = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(post(&state, "/v1/chat/completions", &[], &hi).await.0, 200);
        assert_eq!(used.lock().unwrap().len(), 2);
        assert!(unused.lock().unwrap().is_empty());

        let routing = state.config.routing.as_ref().unwrap();
        let rung = crate::vk::uncredentialed_rung(
            &routing.routes[0],
            &routing.providers,
            &crate::config::OperatorKeys::default(),
            |env: &str| (env == "CARGO_PKG_NAME").then(|| "k".to_owned()),
        );
        assert_eq!(rung, None);
    }
}
