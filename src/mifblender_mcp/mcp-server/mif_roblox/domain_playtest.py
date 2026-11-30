# Copyright 2026 Mifsopo. All Rights Reserved.
"""Play-test depth: stand-in players and the teleport failure path, each measured in one play test (the internal notes, "Play-test
depth: bots and teleports").

- rbx_bots: scripted stand-in players. A server Script staged under Workspace.MifScratch makes humanoid models
  (Players:CreateHumanoidModelFromDescription) in the play server and runs each one's steps - move, touch, equip,
  activate, attack, buy, jump, wait - so PvP, pads, queues and economy code that reacts to bodies runs with no second
  client. Measured on Studio 0.748 (RB3190): a blank-description R15 bot walks 19.2 studs in 1.37 s with MoveTo, its
  parts fire a pad's Touched, Humanoid:EquipTool and Tool:Activate from the server fire the tool's Activated, and
  TakeDamage kills it (Died fires) - all in Run mode with no player and no window.
- rbx_teleport_probe: the game's teleport code run in Studio's play test, and what Studio answers. Measured on 0.748
  (RB3191): TeleportService:TeleportAsync raises at once ("Invalid placeId." for PlaceId 0, "Unable to look up the
  experience of the teleport destination." for a place that is not there); the server's legacy Teleport returns and
  prints "Only TeleportAsync is supported during play testing." with no TeleportInitFailed in 38 s; TeleportToPrivateServer
  raises "Invalid placeId." and fires the server's TeleportInitFailed ("Cannot Teleport in the current Studio context.",
  Failure); a client's Teleport raises and fires TeleportInitFailed on that client; the player stays in the server. A TeleportAsync failure caught by pcall prints nothing, so a game whose failure path is
  silent cannot be told from one that never called: the probe says so instead of passing it.

Declined after measuring (the spec's - [~] items): rbx_network_sim (settings() needs the Plugin capability in a play
test's scripts, RB3192, and the plugin refuses every write under @settings as studio-preference, decision 7) and
rbx_micro_profile (rbx_script_profile already captures the server's ScriptProfiler; ClientStart needs the Plugin
capability and MicroProfilerService's dump is RobloxScriptSecurity, RB3193).

Both tools stage fixed Luau (the sources below; a caller's settings reach it only as attribute JSON) under
Workspace.MifScratch for one rbx_play_probe run, which takes the machine's play-test lock itself, and remove it after,
even when the run fails. NEVER RAISE.
"""
import functools
import json
import math
import re

from mif_roblox import domain_logic as DL
from mif_roblox import logic_luau as LU
from mif_roblox import values as V

__all__ = []

SCRATCH = DL.SCRATCH
BOTS_FOLDER = "MifBots"
BOTS_MARK = "MIFBOTS"
TELE_FOLDER = "MifTeleport"
TELE_MARK = "MIFTELE"
MAX_BOTS = 8
MAX_STEPS = 20
STEP_KINDS = ("move", "touch", "equip", "activate", "attack", "buy", "jump", "wait")
NO_SUCH_PLACE = 9000000000000000     # a place id no place has (below 2^53): the baseline's default destination
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,30}$")
_TELE_LINE = re.compile(r"teleport", re.I)


def _T():
    from mif_roblox import tools as T
    return T


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _num(x, lo=None, hi=None):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        return False
    return (lo is None or x >= lo) and (hi is None or x <= hi)


def _vec(x):
    return isinstance(x, (list, tuple)) and len(x) == 3 and all(_num(v, -1e5, 1e5) for v in x)


def _seq(v):
    """A Luau array as JSON: a list, or {} when Roblox's JSONEncode wrote an empty table as an object."""
    if isinstance(v, list):
        return v
    if isinstance(v, dict):
        return [v[k] for k in sorted(v, key=lambda k: int(k) if str(k).isdigit() else 0)] if v else []
    return []


# ---------------------------------------------------------------- shared Luau helpers
_HELPERS = r'''local function find(path)
	local cur = game
	for i, name in ipairs(path) do
		cur = (i == 1 and game:FindService(name)) or (cur and cur:FindFirstChild(name))
		if cur == nil then return nil end
	end
	return cur
end
local function r2(x) return math.floor(x * 100 + 0.5) / 100 end
local function v3(v) return { r2(v.X), r2(v.Y), r2(v.Z) } end
local function plain(v, depth)
	depth = depth or 0
	local t = typeof(v)
	if t == "number" then
		if v ~= v then return "NaN" end
		if v == math.huge then return "inf" end
		if v == -math.huge then return "-inf" end
		return v
	end
	if t == "string" or t == "boolean" then return v end
	if t == "Instance" then return v:GetFullName() end
	if t == "Vector3" then return v3(v) end
	if t == "table" and depth < 5 then
		local out, n = {}, 0
		for k, x in pairs(v) do
			n += 1
			if n > 200 then break end
			out[tostring(k)] = plain(x, depth + 1)
		end
		return out
	end
	return tostring(v)
end
local function attrs(x)
	local out = {}
	for k, v in pairs(x:GetAttributes()) do out[k] = plain(v) end
	return out
end
local function snapshot(path)
	local x = find(path)
	if x == nil then return { missing = true } end
	local s = { attributes = attrs(x), children = #x:GetChildren() }
	if x:IsA("ValueBase") then s.value = plain(x.Value) end
	return s
end
'''

# ---------------------------------------------------------------- rbx_bots: the runner (server Script)
# Folder attributes: Config (JSON {bots: [{name, at, rig, walkSpeed?, health?, attributes?, steps}], watch: [[path]],
# deadline, players}), Mark.
BOTS_RUNNER = LU.with_emitter(r'''-- MifBridge bots: written by rbx_bots for one play test, removed after. Makes stand-in characters in the play
-- server and runs each one's steps. It does nothing outside Studio or on a client.
local RunService = game:GetService("RunService")
if not RunService:IsStudio() or not RunService:IsServer() then return end
local HttpService = game:GetService("HttpService")
local Players = game:GetService("Players")
local folder = script.Parent
local MARK = folder:GetAttribute("Mark") or "MIFBOTS"
local t0 = os.clock()
--@emitfn
''' + _HELPERS + r'''
local cfg = HttpService:JSONDecode(folder:GetAttribute("Config"))
local deadline = cfg.deadline or 27
local function late() return os.clock() - t0 > deadline end
local want = cfg.players or 0
while #Players:GetPlayers() < want and os.clock() - t0 < 30 do task.wait(0.2) end
for _, p in ipairs(Players:GetPlayers()) do
	if p.Character == nil then pcall(function() p.CharacterAdded:Wait() end) end
end
local bots, report, notMade = {}, {}, {}
local before = {}
for i, path in ipairs(cfg.watch or {}) do before[i] = snapshot(path) end
local function firstCharacter()
	local p = Players:GetPlayers()[1]
	return p and p.Character
end
local function targetOf(step)
	if step.bot then return bots[step.bot] end
	if step.player then return firstCharacter() end
	if step.target then return find(step.target) end
	return nil
end
local function posOf(x)
	if typeof(x) ~= "Instance" then return nil end
	if x:IsA("BasePart") then return x.Position end
	if x:IsA("Model") then return x:GetPivot().Position end
	return nil
end
local function flat(a, b) return Vector3.new(a.X - b.X, 0, a.Z - b.Z).Magnitude end
-- MoveTo gives up after 8 s, so a long walk is asked again; stop says when the walk is close enough.
local function walk(hum, root, goalOf, limit, stop)
	local start = os.clock()
	local ok = false
	while os.clock() - start < limit and not late() do
		local goal = goalOf()
		if goal == nil then break end
		if stop(goal) then ok = true break end
		local done
		local c = hum.MoveToFinished:Connect(function(r) done = r end)
		hum:MoveTo(goal)
		local issued = os.clock()
		while done == nil and os.clock() - issued < 6 and os.clock() - start < limit and not late() do
			task.wait(0.1)
			local g = goalOf()
			if g and stop(g) then done = true end
		end
		c:Disconnect()
		local g = goalOf()
		if g and stop(g) then ok = true break end
		if hum.Health <= 0 then break end
	end
	return ok, os.clock() - start
end
local function makeBot(spec)
	local okM, m = pcall(function()
		local rig = if spec.rig == "R6" then Enum.HumanoidRigType.R6 else Enum.HumanoidRigType.R15
		return Players:CreateHumanoidModelFromDescription(Instance.new("HumanoidDescription"), rig)
	end)
	if not okM then return nil, tostring(m) end
	m.Name = spec.name
	local hum = m:FindFirstChildOfClass("Humanoid")
	if spec.walkSpeed then hum.WalkSpeed = spec.walkSpeed end
	if spec.health then hum.MaxHealth = spec.health hum.Health = spec.health end
	for k, v in pairs(spec.attributes or {}) do m:SetAttribute(k, v) end
	m:SetAttribute("MifBot", true)
	m.Parent = folder
	m:PivotTo(CFrame.new(spec.at[1], spec.at[2], spec.at[3]))
	return m, nil
end
local function runStep(m, step, tool)
	local hum = m:FindFirstChildOfClass("Humanoid")
	local root = m:FindFirstChild("HumanoidRootPart")
	local res = { ["do"] = step["do"], ok = false }
	if hum == nil or root == nil or hum.Health <= 0 then res.error = "the bot is dead or has no Humanoid" return res, tool end
	local kind = step["do"]
	if kind == "wait" then
		task.wait(step.seconds or 1)
		res.ok = true
	elseif kind == "jump" then
		hum.Jump = true
		task.wait(0.6)
		res.ok = true
	elseif kind == "move" then
		local target = step.to == nil and targetOf(step) or nil
		if step.to == nil and target == nil then res.error = "target not found" return res, tool end
		local function goalOf()
			if step.to then return Vector3.new(step.to[1], step.to[2], step.to[3]) end
			return posOf(target)
		end
		local within = step.within or 2.5
		local ok, secs = walk(hum, root, goalOf, step.timeout or 10, function(g) return flat(root.Position, g) <= within end)
		local g = goalOf()
		res.ok, res.seconds, res.at = ok, r2(secs), v3(root.Position)
		if g then res.left = r2(flat(root.Position, g)) end
		if not ok then res.error = "did not reach it in time (" .. tostring(res.left) .. " studs left)" end
	elseif kind == "touch" then
		local part = targetOf(step)
		if part == nil or not part:IsA("BasePart") then res.error = "target is not a BasePart in the play server" return res, tool end
		local hits = 0
		local c = part.Touched:Connect(function(h) if h:IsDescendantOf(m) then hits += 1 end end)
		local ok, secs = walk(hum, root, function() return part.Position end, step.timeout or 10, function() return hits > 0 end)
		task.wait(0.3)
		c:Disconnect()
		res.ok, res.seconds, res.touches, res.at = hits > 0, r2(secs), hits, v3(root.Position)
		if hits == 0 then res.error = "the bot's parts never touched " .. part:GetFullName() end
	elseif kind == "equip" then
		local src = find(step.tool)
		if src == nil or not src:IsA("Tool") then res.error = "tool is not a Tool in the play server" return res, tool end
		local copy = src:Clone()
		copy:SetAttribute("MifBotActivations", 0)
		copy.Activated:Connect(function() copy:SetAttribute("MifBotActivations", (copy:GetAttribute("MifBotActivations") or 0) + 1) end)
		copy.Parent = m
		local okE, e = pcall(function() hum:EquipTool(copy) end)
		task.wait(0.3)
		res.ok = okE and copy.Parent == m
		res.tool = src:GetFullName()
		if not res.ok then res.error = if okE then "the tool did not stay in the bot" else tostring(e) end
		tool = copy
	elseif kind == "activate" then
		if tool == nil or tool.Parent ~= m then res.error = "no tool equipped (an equip step first)" return res, tool end
		local n0 = tool:GetAttribute("MifBotActivations") or 0
		for _ = 1, step.times or 1 do
			pcall(function() tool:Activate() end)
			task.wait(step.interval or 0.5)
		end
		res.activated = (tool:GetAttribute("MifBotActivations") or 0) - n0
		res.ok = res.activated > 0
		if not res.ok then res.error = "Tool.Activated never fired" end
	elseif kind == "attack" then
		local target = targetOf(step)
		local th = target and target:FindFirstChildOfClass("Humanoid")
		if th == nil then res.error = "target has no Humanoid in the play server" return res, tool end
		local range = step.range or 5
		local okW, secs = walk(hum, root, function() return posOf(target) end, step.timeout or 10,
			function(g) return (root.Position - g).Magnitude <= range end)
		res.reached, res.seconds = okW, r2(secs)
		res.healthBefore = r2(th.Health)
		local withTool = tool ~= nil and tool.Parent == m
		res.by = if withTool then "tool" else "damage"
		if okW then
			for _ = 1, step.times or 1 do
				if th.Health <= 0 then break end
				if withTool then pcall(function() tool:Activate() end) else th:TakeDamage(step.damage or 10) end
				task.wait(step.interval or 0.5)
			end
		end
		task.wait(0.3)
		res.healthAfter = r2(th.Health)
		res.died = th.Health <= 0
		res.ok = okW and th.Health < res.healthBefore
		if not okW then res.error = "never came within range " .. tostring(range)
		elseif not res.ok then res.error = "the target's health did not drop" end
	elseif kind == "buy" then
		local mod = find(step.module)
		if mod == nil or not mod:IsA("ModuleScript") then res.error = "module is not a ModuleScript in the play server" return res, tool end
		local okR, M = pcall(require, mod)
		local fn = okR and type(M) == "table" and M[step["function"]]
		if type(fn) ~= "function" then
			res.error = if okR then "the module has no function " .. tostring(step["function"]) else "require failed: " .. tostring(M)
			return res, tool
		end
		local a0 = attrs(m)
		local packed = table.pack(pcall(fn, m, table.unpack(step.args or {})))
		res.attributesBefore, res.attributesAfter = a0, attrs(m)
		if packed[1] then
			res.ok = true
			res.returned = plain(packed[2])
		else
			res.error = "the call raised: " .. tostring(packed[2])
		end
	else
		res.error = "unknown step"
	end
	return res, tool
end
for _, spec in ipairs(cfg.bots) do
	local m, why = makeBot(spec)
	if m then bots[spec.name] = m else table.insert(notMade, { name = spec.name, error = why }) end
end
task.wait(1)
local running = 0
for _, spec in ipairs(cfg.bots) do
	local m = bots[spec.name]
	if m then
		running += 1
		local rep = { name = spec.name, steps = {}, notRun = 0 }
		report[spec.name] = rep
		task.spawn(function()
			local tool
			local hum = m:FindFirstChildOfClass("Humanoid")
			local died = false
			hum.Died:Connect(function() died = true end)
			for i, step in ipairs(spec.steps) do
				if late() then rep.notRun = #spec.steps - i + 1 break end
				local okS, res, t = pcall(runStep, m, step, tool)
				if not okS then res = { ["do"] = step["do"], ok = false, error = "the step raised: " .. tostring(res) } else tool = t end
				res.i = i - 1
				res.t = r2(os.clock() - t0)
				table.insert(rep.steps, res)
			end
			local root = m:FindFirstChild("HumanoidRootPart")
			rep.final = { at = root and v3(root.Position) or nil, health = r2(hum.Health), died = died or hum.Health <= 0,
				attributes = attrs(m) }
			running -= 1
		end)
	end
end
while running > 0 and not late() do task.wait(0.2) end
local after = {}
for i, path in ipairs(cfg.watch or {}) do after[i] = snapshot(path) end
emit("result", { bots = report, notMade = notMade, watchBefore = before, watchAfter = after,
	unfinished = running, players = #Players:GetPlayers(), t = r2(os.clock() - t0) })
''')


def _check_path(v, what):
    parts = V.split_path(v) if isinstance(v, str) else None
    return (parts, None) if parts else (None, "%s is a dot path from game" % what)


def _check_bots(bots, players):
    """(config bots, None) or (None, the refusal): every bot and step checked before anything is written."""
    if not isinstance(bots, list) or not 1 <= len(bots) <= MAX_BOTS:
        return None, "bots is a list of 1-%d bots" % MAX_BOTS
    names = [b.get("name") if isinstance(b, dict) else None for b in bots]
    out = []
    for i, b in enumerate(bots):
        where = "bots[%d]" % i
        if not isinstance(b, dict):
            return None, "%s is an object {name, at, steps, rig?, walk_speed?, health?, attributes?}" % where
        extra = set(b) - {"name", "at", "steps", "rig", "walk_speed", "health", "attributes"}
        if extra:
            return None, "%s has unknown fields %s" % (where, sorted(extra))
        if not isinstance(b.get("name"), str) or not _NAME.match(b["name"]):
            return None, "%s.name is a name: a letter, then letters, digits or _ (31 at most)" % where
        if names.count(b["name"]) > 1:
            return None, "bot name %s is given twice" % b["name"]
        if not _vec(b.get("at")):
            return None, "%s.at is a world point [x, y, z]" % where
        if b.get("rig", "R15") not in ("R15", "R6"):
            return None, "%s.rig is R15 or R6" % where
        if "walk_speed" in b and not _num(b["walk_speed"], 0, 100):
            return None, "%s.walk_speed is 0-100" % where
        if "health" in b and not _num(b["health"], 1, 1e6):
            return None, "%s.health is 1-1000000" % where
        at = b.get("attributes", {})
        if not isinstance(at, dict) or not all(isinstance(k, str) and _NAME.match(k) and
                                               (isinstance(v, (str, bool)) or _num(v)) for k, v in at.items()):
            return None, "%s.attributes is {name: number, string or true/false}" % where
        steps = b.get("steps")
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
            return None, "%s.steps is a list of 1-%d steps" % (where, MAX_STEPS)
        cs = []
        for j, s in enumerate(steps):
            c, err = _check_step(s, "%s.steps[%d]" % (where, j), names, b["name"], players)
            if err:
                return None, err
            cs.append(c)
        spec = {"name": b["name"], "at": list(b["at"]), "rig": b.get("rig", "R15"), "steps": cs}
        if "walk_speed" in b:
            spec["walkSpeed"] = b["walk_speed"]
        if "health" in b:
            spec["health"] = b["health"]
        if at:
            spec["attributes"] = at
        out.append(spec)
    return out, None


_STEP_FIELDS = {"move": {"to", "target", "bot", "player", "within", "timeout"},
                "touch": {"target", "timeout"},
                "equip": {"tool"},
                "activate": {"times", "interval"},
                "attack": {"target", "bot", "player", "range", "damage", "times", "interval", "timeout"},
                "buy": {"module", "function", "args"},
                "jump": set(),
                "wait": {"seconds"}}


def _check_step(s, where, names, own, players):
    if not isinstance(s, dict) or s.get("do") not in STEP_KINDS:
        return None, "%s is an object whose do is one of %s" % (where, ", ".join(STEP_KINDS))
    kind = s["do"]
    extra = set(s) - _STEP_FIELDS[kind] - {"do"}
    if extra:
        return None, "%s (%s) has unknown fields %s; its fields are %s" % (where, kind, sorted(extra),
                                                                        sorted(_STEP_FIELDS[kind]))
    c = {"do": kind}
    for k, lo, hi in (("within", 0.5, 50), ("timeout", 1, 60), ("range", 1, 100), ("damage", 0.01, 1e6),
                      ("interval", 0.05, 5), ("seconds", 0.1, 60)):
        if k in s:
            if not _num(s[k], lo, hi):
                return None, "%s.%s is %g-%g" % (where, k, lo, hi)
            c[k] = s[k]
    if "times" in s:
        if not isinstance(s["times"], int) or isinstance(s["times"], bool) or not 1 <= s["times"] <= 50:
            return None, "%s.times is 1-50" % where
        c["times"] = s["times"]
    if kind in ("move", "attack"):
        given = [k for k in ("to", "target", "bot", "player") if k in s and (k != "to" or kind == "move")]
        if len(given) != 1:
            return None, "%s names one goal: %s" % (where, "to [x, y, z], target (a path), bot (a bot's name) or player "
                                                    "true" if kind == "move" else "target (a path to a Model with a "
                                                    "Humanoid), bot (a bot's name) or player true")
        k = given[0]
        if k == "to":
            if not _vec(s["to"]):
                return None, "%s.to is a world point [x, y, z]" % where
            c["to"] = list(s["to"])
        elif k == "bot":
            if s["bot"] not in names or s["bot"] == own:
                return None, "%s.bot names another bot in this run" % where
            c["bot"] = s["bot"]
        elif k == "player":
            if s["player"] is not True or not players:
                return None, "%s.player true needs players 1 or more (the first player's character)" % where
            c["player"] = True
        else:
            c["target"], err = _check_path(s["target"], where + ".target")
            if err:
                return None, err
    if kind == "touch":
        c["target"], err = _check_path(s.get("target"), where + ".target")
        if err:
            return None, err
    if kind == "equip":
        c["tool"], err = _check_path(s.get("tool"), where + ".tool")
        if err:
            return None, err
    if kind == "buy":
        c["module"], err = _check_path(s.get("module"), where + ".module")
        if err:
            return None, err
        if not isinstance(s.get("function"), str) or not _NAME.match(s["function"]):
            return None, "%s.function is a function name in that module" % where
        c["function"] = s["function"]
        args = s.get("args", [])
        if not isinstance(args, list) or len(args) > 10:
            return None, "%s.args is a list of up to 10 JSON values passed after the bot" % where
        try:
            json.dumps(args)
        except (TypeError, ValueError):
            return None, "%s.args holds JSON values only" % where
        if args:
            c["args"] = args
    return c, None


def _stage_run(folder_name, config, mark, scripts, probe):
    """Stage a folder (Config, Mark) with its scripts under Workspace.MifScratch, run one probe, remove the folder.
    (probe answer or None, staged, error or None)."""
    T = _T()
    err = DL._ensure_scratch()
    if err:
        return None, None, err
    folder = "%s.%s" % (SCRATCH, folder_name)
    items = [("Folder", folder, None, None, {"Config": json.dumps(config), "Mark": mark})]
    items += [("Script", "%s.%s" % (folder, name), {"RunContext": ctx}, src, None) for name, ctx, src in scripts]
    made, err = DL._stage(items)
    r = None
    try:
        if not err:
            r = T.rbx_play_probe("log", **probe)
    finally:
        staged = DL._unstage(made[:1])       # the folder takes its scripts with it
    left = DL._left_problem(staged)
    if err:
        return None, staged, err + ("; " + left if left else "")
    return r, staged, left


def _probe_brief(r):
    return {k: r.get(k) for k in ("ok", "error", "refusedRule", "endedEarly", "recovered", "run") if k in r}


@_tool
def rbx_bots(bots: list, seconds: float = 30, players: int = 0, watch: list = None, timeout: float = None) -> dict:
    "Roblox Studio: run scripted stand-in players in a play test - humanoid characters (Players:CreateHumanoidModelFromDescription, a blank description) made in the play server by a fixed server Script and driven step by step, so PvP, pads, queues and economy code that reacts to bodies runs with no second client - and report what each bot did. bots: 1-8 of {name, at [x, y, z], steps, rig R15 (default) or R6, walk_speed, health, attributes (set on the bot's model: a wallet for buy)}; each bot's steps (up to 20, run in order while all bots run at once) are {do: move, to [x, y, z] | target (a path) | bot (another bot's name) | player true, within (studs, default 2.5), timeout} (Humanoid:MoveTo, asked again past its 8 s give-up), {do: touch, target (a BasePart)} (walk to it until one of the bot's parts fires its Touched), {do: equip, tool (a Tool's path, cloned into the bot, Humanoid:EquipTool)}, {do: activate, times, interval} (Tool:Activate from the server: fires the tool's Activated, so a server-side tool script swings; a tool driven by a LocalScript and a remote does not, since a bot has no client), {do: attack, target | bot | player true, range (default 5), damage (default 10), times, interval, timeout} (walk within range, then Activate the equipped tool, or Humanoid:TakeDamage with no tool; the target's health before and after, died), {do: buy, module (a ModuleScript), function, args} (the module's function called as function(botModel, ...args), what it returned and the bot's attributes before and after: a bot is no Player, so code that needs one - GetPlayerFromCharacter, remotes, MarketplaceService - does not run for it, and the answer says so by its error), {do: jump} and {do: wait, seconds}. players 0 (default) runs Run mode, with no player and no client window; 1-2 starts a multiplayer test whose first player a step can name (player true). watch: up to 20 paths read before the bots start and after they end (Value, attributes, child count). The answer: each bot's steps with ok, seconds, where it stood, what it touched, health and returns, and its final position, health and attributes; watch before and after. ok false when a bot could not be made, a step failed (a move not reached, nothing touched, a tool that did not fire, a target whose health did not drop, a buy that raised), steps were left when seconds ran out, or the runner printed nothing. The bots live in the play test's copy of the place; the runner is written under Workspace.MifScratch.MifBots (scratch mode is enough) and removed after, ok false naming what is left when it could not be. seconds 10-120; timeout (default seconds + 120) bounds the play probe, which takes the machine's play-test lock."
    if not _num(seconds, 10, 120):
        return _no("seconds is 10-120")
    if not isinstance(players, int) or isinstance(players, bool) or not 0 <= players <= 2:
        return _no("players is 0 (Run mode, no player) or 1-2 (a multiplayer test)")
    cbots, err = _check_bots(bots, players)
    if err:
        return _no(err)
    watch_parts = []
    if watch is not None:
        if not isinstance(watch, list) or len(watch) > 20:
            return _no("watch is a list of up to 20 paths")
        for i, p in enumerate(watch):
            parts, err = _check_path(p, "watch[%d]" % i)
            if err:
                return _no(err)
            watch_parts.append(parts)
    timeout = seconds + 120 if timeout is None else timeout
    if not _num(timeout, seconds + 30, seconds + 600):
        return _no("timeout is seconds + 30 to seconds + 600")
    cfg = {"bots": cbots, "watch": watch_parts, "deadline": seconds - 3, "players": players}
    probe = dict(seconds=seconds, timeout=timeout)
    if players:
        probe["players"] = players
    else:
        probe["run_mode"] = True
    r, staged, err = _stage_run(BOTS_FOLDER, cfg, BOTS_MARK, [("BotsRunner", "Server", BOTS_RUNNER)], probe)
    out = {"staged": staged, "mode": "run" if not players else "multiplayer", "players": players}
    if r is None:
        return dict(out, ok=False, ran=False, error=err)
    out["probe"] = _probe_brief(r)
    res = (DL.marked(r, BOTS_MARK).get("result") or [None])[-1]
    problems = [err] if err else []
    if not isinstance(res, dict):
        problems.append("the bots runner printed no result (probe %s: %s)" % (
            "ok" if r.get("ok") else "failed", r.get("error") or "did its script run?"))
        return dict(out, ok=False, error="; ".join(problems), errors=r.get("errors"))
    rep = res.get("bots") if isinstance(res.get("bots"), dict) else {}
    out_bots = []
    for spec in cbots:
        b = rep.get(spec["name"])
        if not isinstance(b, dict):
            out_bots.append({"name": spec["name"], "made": False})
            continue
        steps = _seq(b.get("steps"))
        out_bots.append({"name": spec["name"], "made": True, "steps": steps, "notRun": b.get("notRun") or 0,
                         "final": b.get("final")})
        for s in steps:
            if isinstance(s, dict) and not s.get("ok"):
                problems.append("%s step %s (%s): %s" % (spec["name"], s.get("i"), s.get("do"), s.get("error") or "failed"))
        if b.get("notRun"):
            problems.append("%s: %d step(s) not run before seconds ran out" % (spec["name"], b["notRun"]))
        if len(steps) + (b.get("notRun") or 0) < len(spec["steps"]) and not b.get("notRun"):
            problems.append("%s ran %d of %d steps (the run ended first)" % (spec["name"], len(steps), len(spec["steps"])))
    not_made = _seq(res.get("notMade"))
    for nm in not_made:
        problems.append("bot %s was not made: %s" % (nm.get("name"), nm.get("error")))
    for b in out_bots:
        if not b["made"] and not any(nm.get("name") == b["name"] for nm in not_made):
            problems.append("bot %s printed no report" % b["name"])
    if res.get("unfinished"):
        problems.append("%s bot(s) were still on a step when seconds ran out" % res["unfinished"])
    out.update(bots=out_bots, notMade=not_made, ranSeconds=res.get("t"), playersSeen=res.get("players"),
               errors=r.get("errors") or [])
    if watch_parts:
        wb, wa = _seq(res.get("watchBefore")), _seq(res.get("watchAfter"))
        out["watch"] = [{"path": watch[i], "before": wb[i] if i < len(wb) else None,
                         "after": wa[i] if i < len(wa) else None} for i in range(len(watch_parts))]
    if not r.get("ok"):
        problems.append("the play probe failed: %s" % r.get("error"))
    if problems:
        out.update(ok=False, error="; ".join(problems))
    else:
        out["ok"] = True
    return out


# ---------------------------------------------------------------- rbx_teleport_probe
# Folder attributes: Config (JSON {trigger: {kind, ...}, placeId, settle, window, baseline}), Mark; Go (set by the
# server when the trigger fires, read by the client).
TELE_SERVER = LU.with_emitter(r'''-- MifBridge teleport probe, server half: written by rbx_teleport_probe for one play test, removed after. It
-- records TeleportInitFailed, runs the trigger the caller named, and asks TeleportAsync itself only at the end.
local RunService = game:GetService("RunService")
if not RunService:IsStudio() or not RunService:IsServer() then return end
local HttpService = game:GetService("HttpService")
local Players = game:GetService("Players")
local TS = game:GetService("TeleportService")
local folder = script.Parent
local MARK = folder:GetAttribute("Mark") or "MIFTELE"
local t0 = os.clock()
--@emitfn
''' + _HELPERS + r'''
local cfg = HttpService:JSONDecode(folder:GetAttribute("Config"))
local events = {}
TS.TeleportInitFailed:Connect(function(p, result, msg, placeId)
	table.insert(events, { side = "server", player = p.Name, result = tostring(result), message = tostring(msg),
		placeId = placeId, t = r2(os.clock() - t0) })
end)
local p = Players:GetPlayers()[1] or Players.PlayerAdded:Wait()
local char = p.Character or p.CharacterAdded:Wait()
task.wait(cfg.settle or 2)
local trig = cfg.trigger or { kind = "none" }
local fired = { kind = trig.kind, t = r2(os.clock() - t0) }
if trig.kind == "call" then
	local mod = find(trig.module)
	if mod == nil or not mod:IsA("ModuleScript") then
		fired.error = "module is not a ModuleScript in the play server"
	else
		local okR, M = pcall(require, mod)
		local fn = okR and type(M) == "table" and M[trig["function"]]
		if type(fn) ~= "function" then
			fired.error = if okR then "the module has no function " .. tostring(trig["function"]) else "require failed: " .. tostring(M)
		else
			local done = false
			task.spawn(function()
				local packed = table.pack(pcall(fn, p, table.unpack(trig.args or {})))
				fired.raised = not packed[1]
				if packed[1] then fired.returned = plain(packed[2]) else fired.raisedWith = tostring(packed[2]) end
				done = true
			end)
			local w = os.clock()
			while not done and os.clock() - w < (cfg.window or 10) do task.wait(0.1) end
			fired.returnedInTime = done
		end
	end
elseif trig.kind == "touch" then
	local part = find(trig.target)
	if part == nil or not part:IsA("BasePart") then
		fired.error = "target is not a BasePart in the play server"
	else
		char:PivotTo(part.CFrame + Vector3.new(0, part.Size.Y / 2 + 3, 0))
		fired.placedAt = v3(char:GetPivot().Position)
	end
elseif trig.kind == "remote" then
	folder:SetAttribute("Go", os.clock())
end
local w0 = os.clock()
while os.clock() - w0 < (cfg.window or 10) do task.wait(0.2) end
local out = { trigger = fired, events = events, stillIn = p.Parent == Players, alive = (p.Character ~= nil and
	p.Character:FindFirstChildOfClass("Humanoid") ~= nil and p.Character:FindFirstChildOfClass("Humanoid").Health > 0),
	player = p.Name }
print(MARK .. "-BASELINE-START")
if cfg.baseline then
	local tb = os.clock()
	local okB, e = pcall(function() return TS:TeleportAsync(cfg.placeId, { p }) end)
	out.baseline = { placeId = cfg.placeId, raised = not okB, answer = tostring(e), seconds = r2(os.clock() - tb) }
	task.wait(1)
	out.stillInAfterBaseline = p.Parent == Players
end
emit("result", out)
''')

TELE_CLIENT = LU.with_emitter(r'''-- MifBridge teleport probe, client half: written by rbx_teleport_probe for one play test, removed after. It
-- records this client's TeleportInitFailed and, for a remote trigger, fires the caller's remote once when the server
-- says go.
local RunService = game:GetService("RunService")
if not RunService:IsStudio() or not RunService:IsClient() then return end
local HttpService = game:GetService("HttpService")
local TS = game:GetService("TeleportService")
local folder = script.Parent
local MARK = folder:GetAttribute("Mark") or "MIFTELE"
local t0 = os.clock()
--@emitfn
''' + _HELPERS + r'''
local cfg = HttpService:JSONDecode(folder:GetAttribute("Config"))
local events = {}
TS.TeleportInitFailed:Connect(function(_p, result, msg, placeId)
	table.insert(events, { side = "client", result = tostring(result), message = tostring(msg), placeId = placeId,
		t = r2(os.clock() - t0) })
end)
local trig = cfg.trigger or { kind = "none" }
local fired = {}
if trig.kind == "remote" then
	while folder:GetAttribute("Go") == nil and os.clock() - t0 < 60 do task.wait(0.1) end
	local rem = find(trig.remote)
	if rem == nil then
		fired.error = "remote not found on the client"
	elseif rem:IsA("RemoteEvent") or rem:IsA("UnreliableRemoteEvent") then
		local okF, e = pcall(function() rem:FireServer(table.unpack(trig.args or {})) end)
		fired.sent = okF
		if not okF then fired.error = tostring(e) end
	elseif rem:IsA("RemoteFunction") then
		task.spawn(function()
			local packed = table.pack(pcall(function() return rem:InvokeServer(table.unpack(trig.args or {})) end))
			fired.sent = true
			if packed[1] then fired.returned = plain(packed[2]) else fired.error = tostring(packed[2]) end
		end)
	else
		fired.error = "remote is a " .. rem.ClassName .. ", not a RemoteEvent or RemoteFunction"
	end
end
task.wait((cfg.window or 10) - 1)
emit("client", { events = events, trigger = fired })
''')


@_tool
def rbx_teleport_probe(trigger: dict = None, seconds: float = 30, place_id: int = None, expect: str = None,
                       baseline: bool = True, timeout: float = None) -> dict:
    "Roblox Studio: run the game's teleport code in a one-player play test and report what Studio answered and whether the game handled the failure. Studio cannot teleport (measured on 0.748): TeleportAsync raises at once (\"Invalid placeId.\" for PlaceId 0, \"Unable to look up the experience of the teleport destination.\" for a place that is not there), the server's legacy Teleport returns and prints \"Only TeleportAsync is supported during play testing.\" (no TeleportInitFailed), TeleportToPrivateServer raises and fires the server's TeleportInitFailed (\"Cannot Teleport in the current Studio context.\", Failure), and a client's Teleport raises and fires TeleportInitFailed on that client - so every teleport takes its failure path here. trigger starts the game's code: {call: a ModuleScript path, function, args} (the server calls function(player, ...args); raised says whether an error escaped it), {touch: a BasePart path} (the player's character is put on the part, 3 studs above it), {remote: a RemoteEvent or RemoteFunction path, args} (the client fires it once, with those JSON args), or none (default: the game's own code runs, a queue's timer, during the window). The probe records TeleportInitFailed on the server and the client, the Output lines naming a teleport, and the script errors; then, with baseline true (default), the server itself asks TeleportAsync(place_id, default 9000000000000000, a place no place has) for the player and reports what this Studio answers - after the window, so it never counts as the game's. expect: a piece of the line the game's failure path prints or warns (its message to the player or its log), which must be seen. ok false when a teleport error escaped the game's code (a script error naming teleport, or raised true), when the player was lost or died, when the trigger could not run, when expect was not seen, or when nothing showed a teleport attempt at all: a TeleportAsync failure caught by pcall prints nothing (measured), so a silent failure path looks the same as no call - give expect, or have the failure path print. The probe's two scripts are written under Workspace.MifScratch.MifTeleport (scratch mode is enough) and removed after (ok false, naming what is left, when they could not be). seconds 15-120 (the window is seconds minus 12); timeout (default seconds + 120) bounds the play probe, which takes the machine's play-test lock."
    if not _num(seconds, 15, 120):
        return _no("seconds is 15-120")
    trig = {"kind": "none"}
    if trigger is not None:
        if not isinstance(trigger, dict):
            return _no("trigger is {call, function, args}, {touch} or {remote, args}")
        kinds = [k for k in ("call", "touch", "remote") if k in trigger]
        if len(kinds) != 1:
            return _no("trigger names one of call (a ModuleScript path, with function), touch (a BasePart path) or "
                       "remote (a remote's path)")
        kind = kinds[0]
        allowed = {"call": {"call", "function", "args"}, "touch": {"touch"}, "remote": {"remote", "args"}}[kind]
        if set(trigger) - allowed:
            return _no("trigger %s takes %s; unknown: %s" % (kind, sorted(allowed), sorted(set(trigger) - allowed)))
        parts, err = _check_path(trigger[kind], "trigger.%s" % kind)
        if err:
            return _no(err)
        trig = {"kind": kind, {"call": "module", "touch": "target", "remote": "remote"}[kind]: parts}
        if kind == "call":
            if not isinstance(trigger.get("function"), str) or not _NAME.match(trigger["function"]):
                return _no("trigger.function is a function name in that module")
            trig["function"] = trigger["function"]
        if "args" in trigger:
            args = trigger["args"]
            try:
                json.dumps(args)
            except (TypeError, ValueError):
                args = None
            if not isinstance(args, list) or len(args) > 10:
                return _no("trigger.args is a list of up to 10 JSON values")
            trig["args"] = args
    if place_id is None:
        place_id = NO_SUCH_PLACE
    if not isinstance(place_id, int) or isinstance(place_id, bool) or not 0 <= place_id < 2 ** 53:
        return _no("place_id is a whole number, 0 or more")
    if expect is not None and (not isinstance(expect, str) or not 3 <= len(expect) <= 200):
        return _no("expect is 3-200 characters of the line the failure path prints")
    if not isinstance(baseline, bool):
        return _no("baseline is true or false")
    timeout = seconds + 120 if timeout is None else timeout
    if not _num(timeout, seconds + 30, seconds + 600):
        return _no("timeout is seconds + 30 to seconds + 600")
    cfg = {"trigger": trig, "placeId": place_id, "settle": 2, "window": seconds - 12, "baseline": baseline}
    r, staged, err = _stage_run(TELE_FOLDER, cfg, TELE_MARK,
                                [("TeleportServer", "Server", TELE_SERVER), ("TeleportClient", "Client", TELE_CLIENT)],
                                dict(seconds=seconds, players=1, clients=True, timeout=timeout))
    out = {"staged": staged, "trigger": trig["kind"]}
    if r is None:
        return dict(out, ok=False, ran=False, error=err)
    out["probe"] = _probe_brief(r)
    got = DL.marked(r, TELE_MARK)
    res = (got.get("result") or [None])[-1]
    cli = (got.get("client") or [None])[-1]
    problems = [err] if err else []
    if not isinstance(res, dict):
        problems.append("the teleport probe's server printed no result (probe %s: %s)" % (
            "ok" if r.get("ok") else "failed", r.get("error") or "did its script run?"))
        return dict(out, ok=False, error="; ".join(problems), errors=r.get("errors"))
    # the game's lines: the server's Output up to the baseline marker, then each client's
    server_lines = []
    for m in r.get("logs") or []:
        s = m.get("message") if isinstance(m, dict) else m
        if not isinstance(s, str):
            continue
        if s.startswith(TELE_MARK + "-BASELINE-START"):
            break
        server_lines.append(s)
    client_lines = []
    for c in r.get("clients") or []:
        for m in (c.get("logs") or c.get("output") or []) if isinstance(c, dict) else []:
            s = m.get("message") if isinstance(m, dict) else m
            if isinstance(s, str):
                client_lines.append(s)
    lines = [s for s in server_lines + client_lines if not s.startswith(TELE_MARK) and "[MifBridge]" not in s]
    tele_lines = [s for s in lines if _TELE_LINE.search(s)]
    events = _seq(res.get("events")) + (_seq(cli.get("events")) if isinstance(cli, dict) else [])
    errors = [e for e in r.get("errors") or [] if not isinstance(e, dict) or "Mif" not in str(e.get("script"))]
    escaped = [e for e in errors if _TELE_LINE.search(str(e.get("message") if isinstance(e, dict) else e))]
    fired = res.get("trigger") or {}
    cfired = (cli.get("trigger") if isinstance(cli, dict) else None) or {}
    out.update(fired=fired, clientFired=cfired, teleportInitFailed=events, teleportLines=tele_lines[:50],
               escapedErrors=escaped[:20], scriptErrors=errors[:20], stillIn=res.get("stillIn"),
               alive=res.get("alive"), baseline=res.get("baseline"))
    if expect is not None:
        out["expectSeen"] = any(expect in s for s in lines)
    seen = bool(events or tele_lines or out.get("expectSeen"))
    if fired.get("error"):
        problems.append("the trigger could not run: %s" % fired["error"])
    if trig["kind"] == "remote" and not cfired.get("sent"):
        problems.append("the client did not fire the remote: %s" % (cfired.get("error") or "no client report"))
    if fired.get("raised"):
        problems.append("the game's function raised: %s" % fired.get("raisedWith"))
    elif trig["kind"] == "call" and fired.get("returnedInTime") is False:
        out["warning"] = "the game's function had not returned when the window ended"
    if escaped:
        problems.append("%d teleport error(s) escaped the game's code: %s" % (len(escaped), "; ".join(
            str(e.get("message") if isinstance(e, dict) else e)[:160] for e in escaped[:3])))
    if res.get("stillIn") is False:
        problems.append("the player left the server during the window")
    elif res.get("alive") is False:
        problems.append("the player's character was dead or gone at the end of the window")
    if expect is not None and not out["expectSeen"]:
        problems.append("the failure path's line (%r) was not seen in the Output" % expect)
    if not seen and expect is None and not fired.get("raised") and not escaped:
        problems.append("nothing showed a teleport attempt: no TeleportInitFailed and no teleport line. A TeleportAsync "
                        "failure caught by pcall prints nothing in Studio, so a silent failure path cannot be told from "
                        "no call: give expect, or print or warn in the failure path")
    if baseline and not isinstance(res.get("baseline"), dict):
        problems.append("the baseline TeleportAsync answered nothing")
    if not r.get("ok"):
        problems.append("the play probe failed: %s" % r.get("error"))
    out["handled"] = seen and not escaped and not fired.get("raised") and res.get("stillIn") is not False
    if problems:
        out.update(ok=False, error="; ".join(problems))
    else:
        out["ok"] = True
    return out
