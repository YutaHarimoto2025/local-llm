import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { test } from "node:test"

import {
  MARKER,
  addToSystem,
  buildSuffix,
  decide,
  isTarget,
  readPolicy,
} from "./qwen4-policy-core.js"

const repo = fs.mkdtempSync(path.join(os.tmpdir(), "qwen4-policy-"))
fs.mkdirSync(path.join(repo, "configs", "prompts"), { recursive: true })
fs.writeFileSync(path.join(repo, "configs", "prompts", "anti-loop.md"), "ANTI-LOOP")
fs.writeFileSync(path.join(repo, "configs", "prompts", "japanese-output.md"), "JAPANESE")

const policy = {
  enabled: true,
  allowlist: [{ providerID: "lmstudio", modelID: "qwen4-35b-a3b" }],
  instructions: ["anti_loop", "japanese_output"],
  debug: false,
}
const target = { providerID: "lmstudio", id: "qwen4-35b-a3b" }

test("target allowlisted model gets both instructions", () => {
  assert.equal(isTarget(policy, target), true)
  const suffix = buildSuffix(policy, repo)
  assert.match(suffix, new RegExp(MARKER))
  assert.match(suffix, /ANTI-LOOP/)
  assert.match(suffix, /JAPANESE/)
})

test("external providers and other models are untouched", () => {
  assert.equal(isTarget(policy, { providerID: "openai", id: "gpt-5" }), false)
  assert.equal(isTarget(policy, { providerID: "lmstudio", id: "other-model" }), false)
  assert.equal(decide(policy, { model: { providerID: "openai", id: "gpt-5" } }, repo).apply, false)
})

test("disabled policy adds nothing", () => {
  assert.equal(decide({ ...policy, enabled: false }, { model: target }, repo).apply, false)
  assert.equal(decide({ ...policy, instructions: [] }, { model: target }, repo).apply, false)
})

test("system suffix is added once and deduplicates", () => {
  const event = { system: [{ type: "text", text: "base" }] }
  assert.equal(addToSystem(event, buildSuffix(policy, repo)), true)
  assert.equal(addToSystem(event, buildSuffix(policy, repo)), false)
  assert.equal(event.system.length, 2)
  assert.match(event.system[1].text, new RegExp(MARKER))

  const preset = { system: [{ type: "text", text: MARKER }] }
  assert.equal(addToSystem(preset, buildSuffix(policy, repo)), false)
})

test("policy file toggles instructions independently", () => {
  fs.writeFileSync(
    path.join(repo, "configs", "reasoning-policy.json"),
    JSON.stringify({
      enabled: true,
      allowlist: [{ providerID: "yasakani", modelID: "qwen4-35b-a3b" }],
      instructions: { anti_loop: true, japanese_output: false },
    }),
  )
  const loaded = readPolicy(repo)
  assert.equal(loaded.enabled, true)
  assert.deepEqual(loaded.instructions, ["anti_loop"])
  assert.equal(isTarget(loaded, { providerID: "yasakani", id: "qwen4-35b-a3b" }), true)
})

test("plugin setup applies the hook only to allowlisted models", async () => {
  process.env.LOCAL_LLM_HOME = repo
  process.env.LOCAL_LLM_POLICY_ENABLED = "1"
  process.env.LOCAL_LLM_POLICY_INSTRUCTIONS = "anti_loop,japanese_output"
  fs.writeFileSync(
    path.join(repo, "configs", "reasoning-policy.json"),
    JSON.stringify({
      enabled: false,
      allowlist: [{ providerID: "lmstudio", modelID: "qwen4-35b-a3b" }],
      instructions: { anti_loop: false, japanese_output: false },
    }),
  )
  const plugin = (await import("./qwen4-policy.js")).default
  let handler
  await plugin.setup({ session: { hook: async (_name, fn) => { handler = fn } } })
  const allowed = { model: target, agent: "build", system: [] }
  handler(allowed)
  assert.equal(allowed.system.length, 1)
  assert.match(allowed.system[0].text, /ANTI-LOOP/)

  const external = { model: { providerID: "openai", id: "gpt-5" }, agent: "build", system: [] }
  handler(external)
  assert.equal(external.system.length, 0)

  const switched = { model: { providerID: "lmstudio", id: "other-model" }, agent: "build", system: [] }
  handler(switched)
  assert.equal(switched.system.length, 0)
  delete process.env.LOCAL_LLM_HOME
  delete process.env.LOCAL_LLM_POLICY_ENABLED
  delete process.env.LOCAL_LLM_POLICY_INSTRUCTIONS
})
