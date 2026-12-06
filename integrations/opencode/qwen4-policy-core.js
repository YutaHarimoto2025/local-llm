// Pure helpers for the Qwen4 reasoning-policy plugin. No OpenCode dependency.
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

export const MARKER = "<!-- local-llm:reasoning-policy -->"

export const defaultRepo = () =>
  process.env.LOCAL_LLM_HOME || path.join(os.homedir(), "workspace", "local-llm")

export const readPolicy = (repo = defaultRepo()) => {
  const file = path.join(repo, "configs", "reasoning-policy.json")
  let raw = {}
  try {
    raw = JSON.parse(fs.readFileSync(file, "utf8"))
  } catch {
    return { enabled: false, allowlist: [], instructions: {}, debug: false }
  }
  const forced = process.env.LOCAL_LLM_POLICY_ENABLED
  const enabled = forced === undefined ? raw.enabled === true : forced === "1"
  const list = Array.isArray(raw.instructions)
    ? raw.instructions
    : Object.entries(raw.instructions ?? {}).filter(([, value]) => value === true).map(([key]) => key)
  const override = process.env.LOCAL_LLM_POLICY_INSTRUCTIONS
  const instructions = override === undefined ? list : override.split(",").map((item) => item.trim()).filter(Boolean)
  return {
    enabled,
    allowlist: Array.isArray(raw.allowlist) ? raw.allowlist : [],
    instructions,
    debug: raw.debug === true || process.env.LOCAL_LLM_POLICY_DEBUG === "1",
  }
}

export const isTarget = (policy, model) =>
  Boolean(
    model &&
      policy.allowlist.some(
        (item) => item.providerID === model.providerID && item.modelID === model.id,
      ),
  )

export const readInstruction = (repo, name) => {
  const files = { anti_loop: "anti-loop.md", japanese_output: "japanese-output.md" }
  const file = files[name]
  if (!file) return ""
  try {
    return fs.readFileSync(path.join(repo, "configs", "prompts", file), "utf8").trim()
  } catch {
    return ""
  }
}

export const buildSuffix = (policy, repo = defaultRepo()) => {
  const parts = policy.instructions.map((name) => readInstruction(repo, name)).filter(Boolean)
  if (parts.length === 0) return ""
  return [MARKER, parts.join("\n\n")].join("\n") + "\n"
}

const partText = (part) => (typeof part === "string" ? part : part?.text ?? "")

export const addToSystem = (event, suffix) => {
  if (!suffix) return false
  const system = Array.isArray(event.system) ? event.system : []
  if (system.some((part) => partText(part).includes(MARKER))) return false
  system.push({ type: "text", text: suffix })
  event.system = system
  return true
}

export const decide = (policy, event, repo = defaultRepo()) => {
  if (!policy.enabled || !isTarget(policy, event.model)) return { apply: false, suffix: "" }
  const suffix = buildSuffix(policy, repo)
  return { apply: Boolean(suffix), suffix }
}
