// OpenCode V2 plugin: add reasoning-efficiency and Japanese-output prompts
// only for allowlisted local Qwen4 models. Disabled by default.
//
// Canonical prompt text and the allowlist live in the local-llm repository
// (configs/prompts and configs/reasoning-policy.json). This plugin reads them
// on every model request, so edits apply without restarting OpenCode.
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

import {
  MARKER,
  addToSystem,
  decide,
  defaultRepo,
  readPolicy,
} from "./qwen4-policy-core.js"

const logPath = () => path.join(os.homedir(), ".local", "share", "opencode", "reasoning-policy.jsonl")

const log = (policy, event, applied) => {
  if (!policy.debug) return
  try {
    fs.mkdirSync(path.dirname(logPath()), { recursive: true })
    fs.appendFileSync(
      logPath(),
      JSON.stringify({
        timestamp: new Date().toISOString(),
        providerID: event.model?.providerID,
        modelID: event.model?.id,
        agent: event.agent,
        instructions: policy.instructions,
        applied,
        systemLength: Array.isArray(event.system) ? event.system.length : 0,
        markerPresent: Array.isArray(event.system)
          ? event.system.some((part) => (typeof part === "string" ? part : part?.text ?? "").includes(MARKER))
          : false,
      }) + "\n",
    )
  } catch {
    // Logging must never break a model request.
  }
}

export default {
  id: "qwen4-reasoning-policy",

  async setup(ctx) {
    await ctx.session.hook("context", (event) => {
      const repo = defaultRepo()
      const policy = readPolicy(repo)
      const { apply, suffix } = decide(policy, event, repo)
      if (!apply || !addToSystem(event, suffix)) {
        log(policy, event, false)
        return
      }
      log(policy, event, true)
    })
  },
}
