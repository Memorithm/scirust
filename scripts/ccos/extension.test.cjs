// Load the vendored extension's actual entry and renderer, with no editor or shell.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { createRequire } = require("node:module");
const { resolve } = require("node:path");
const test = require("node:test");
const { compileFunction } = require("node:vm");

test("ccos.focus only shows the shield when a workspace provides a trace", async () => {
  const root = resolve(__dirname, "../../external/ccos-core/editors/vscode");
  const manifest = require(resolve(root, "package.json"));
  const entry = resolve(root, manifest.main);
  const localRequire = createRequire(entry);
  let command, warning, trace, rendered;
  const panel = {
    onDidDispose() {},
    webview: { cspSource: "vscode-resource:", onDidReceiveMessage() {} },
    reveal() { rendered = this.webview.html; },
  };
  const vscode = {
    commands: {
      registerCommand(name, callback) {
        assert.equal(name, manifest.contributes.commands[0].command);
        command = callback;
        return { dispose() {} };
      },
    },
    workspace: { getConfiguration: () => ({ get: (_, value) => value }) },
    ProgressLocation: { Window: 1 },
    ViewColumn: { Beside: 2 },
    window: {
      showWarningMessage(message) { warning = message; },
      withProgress: (_, run) => run(),
      createWebviewPanel: () => panel,
    },
  };
  const mocks = {
    vscode,
    fs: { writeFileSync(file, text) { trace = { file, text }; } },
    child_process: {
      exec(cmd, options, done) {
        assert.equal(cmd, "cargo test");
        assert.equal(options.cwd, root);
        done(new Error("test failure"), "", "panic in writer");
      },
      execFile(bin, args, options, done) {
        assert.equal(bin, "ccos");
        assert.equal(options.cwd, root);
        assert.equal(args[0], "focus");
        assert.equal(args.at(-1), "--json");
        assert.equal(args[args.indexOf("--input") + 1], trace.file);
        assert.match(trace.text, /panic in writer/);
        done(null, JSON.stringify({
          message: "panic in writer",
          entries: [{ file: "src/config.rs", role: "cause", content: "Vec<u8>" }],
        }));
      },
    },
  };
  const extension = {};
  compileFunction(readFileSync(entry, "utf8"), ["exports", "require"], { filename: entry })(
    extension, (name) => mocks[name] ?? localRequire(name)
  );
  extension.activate({ subscriptions: [] });
  await command();
  assert.match(warning, /open a Rust workspace/);
  assert.equal(trace, undefined);
  assert.equal(rendered, undefined);

  vscode.workspace.workspaceFolders = [{ uri: { fsPath: root } }];
  await command();
  assert.match(rendered, /data-file="src\/config\.rs"/);
  assert.match(rendered, /Vec&lt;u8&gt;/);
});
