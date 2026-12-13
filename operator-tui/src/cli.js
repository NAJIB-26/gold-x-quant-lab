import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { statSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";

const root = resolve(process.env.GOLD_X_QUANT_ROOT ?? "..");
const artifactsRoot = resolve(process.env.GOLD_X_QUANT_ARTIFACTS ?? join(root, "artifacts"));
const monitoringRoot = join(artifactsRoot, "monitoring");

function shell(command, args = []) {
  const result = spawnSync(command, args, { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  if (result.error) return `Unavailable: ${result.error.message}`;
  return (result.stdout || result.stderr || "").trim();
}

function newestJson(directory, matcher) {
  if (!existsSync(directory)) return null;
  const files = readdirSync(directory)
    .filter((name) => matcher.test(name))
    .map((name) => ({ name, mtime: requireStat(join(directory, name)) }))
    .sort((a, b) => b.mtime - a.mtime);
  return files[0] ? join(directory, files[0].name) : null;
}

function requireStat(path) {
  try { return statSync(path).mtimeMs; } catch { return 0; }
}

function latestReport() {
  const candidates = [];
  for (const directory of [monitoringRoot, artifactsRoot]) {
    if (!existsSync(directory)) continue;
    for (const name of readdirSync(directory)) {
      if (/daily.*report.*\.json$|report.*daily.*\.json$/i.test(name)) candidates.push(join(directory, name));
    }
  }
  return candidates.sort((a, b) => requireStat(b) - requireStat(a))[0] ?? null;
}

function printReport() {
  const path = latestReport();
  if (!path) return console.log("لا يوجد تقرير يومي محفوظ.");
  try {
    const report = JSON.parse(readFileSync(path, "utf8"));
    console.log(JSON.stringify({
      path,
      overall_status: report.overall_status ?? report.status ?? "UNKNOWN",
      as_of_utc: report.as_of_utc ?? null,
      pipeline: report.pipeline?.status ?? null,
      signals: report.signals?.status ?? null,
      paper_execution: report.paper_execution?.status ?? null,
      risk: report.risk?.status ?? null,
      alerts_open: report.alerts?.open_count ?? null,
      paper_only: report.paper_only ?? true,
      live_execution_allowed: report.live_execution_allowed ?? false
    }, null, 2));
  } catch (error) {
    console.error(`تعذر قراءة التقرير: ${error.message}`);
    process.exitCode = 1;
  }
}

function runMonitoring() {
  const script = join(root, "scripts", "run_monitoring_snapshot.py");
  if (!existsSync(script)) return console.log("لم يتم العثور على مشغل المراقبة.");
  const result = spawnSync("python3", [script], { cwd: root, encoding: "utf8", stdio: "inherit" });
  if (result.status !== 0) process.exitCode = result.status ?? 1;
}

function showActions() {
  console.log(shell("gh", ["run", "list", "--limit", "10", "--json", "databaseId,name,status,conclusion,createdAt"]));
}

function help() {
  console.log(`
Gold X Quant Lab — Operator TUI (optional)

status       عرض ملخص آخر تقرير يومي
monitor      تشغيل snapshot المراقبة فقط
report       عرض أحدث تقرير JSON مختصر
actions      عرض آخر GitHub Actions عبر gh إن كان مثبتًا
help         عرض هذه المساعدة
quit         الخروج

هذا المشغل لا يشغل CrewAI تلقائيًا، ولا يرسل أوامر، ولا يغير CIO_GATE.
وضع OpenRouter Agent اختياري ومنفصل، ولا يعمل إلا عبر تكامل صريح موثق في README.
`);
}

function dispatch(command) {
  switch (command.trim().toLowerCase()) {
    case "status":
    case "report": return printReport();
    case "monitor": return runMonitoring();
    case "actions": return showActions();
    case "help": return help();
    case "quit":
    case "exit": return false;
    case "": return true;
    default: console.log("أمر غير معروف. اكتب help."); return true;
  }
}

if (process.argv[2]) {
  dispatch(process.argv.slice(2).join(" "));
} else {
  help();
  const rl = createInterface({ input: process.stdin, output: process.stdout, prompt: "gold-x> " });
  rl.prompt();
  rl.on("line", (line) => { if (dispatch(line) === false) rl.close(); else rl.prompt(); });
  rl.on("close", () => process.exit(0));
}
