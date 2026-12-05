# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox static reads of a game's receipts, data store keys, teleports, leaderstats, screens and inputs (lane rbxgrow-p;
script_audits3.py does the checks, this module reads the scripts and the place).

The scripts come from the connected Studio (script_scan under root), a saved place (file: .rbxlx or binary .rbxl) or a
folder of .lua/.luau files - domain_logic._audit_sources, through domain_audit._sources. The audits that compare the
scripts with the place read it by the route the scripts came from: rbx_leaderstats_audit through domain_audit._place
(the instance tree, as rbx_reference_audit reads it), rbx_screen_flow_map and rbx_input_map through domain_audit2._place
(properties read the same from a file and from Studio). A folder has no place: what that leaves unread is said in
notChecked, or the call is refused when the place is the point (the screen map).
Read only. NEVER RAISE.
"""
import functools
from typing import Any

from mif_roblox import script_audits as SX
from mif_roblox import script_audits3 as S3

__all__ = []


def _T():
    from mif_roblox import tools as T
    return T


def _DA():
    from mif_roblox import domain_audit as DA
    return DA


def _D2():
    from mif_roblox import domain_audit2 as D2
    return D2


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


def _scripts_only(name, root, file, folder, max_scripts, check, empty_why):
    DA = _DA()

    def run(sources, _tree):
        r = check(sources)
        if r.get("empty"):
            r["emptyWhy"] = empty_why % len(sources)
        return r
    return DA._severity_gate(DA._go(name, root, file, folder, max_scripts, run))


def _with_gui_place(name, root, file, folder, max_scripts, place_root, want, run):
    """Scripts by the three routes, then the place's properties by domain_audit2._place under place_root (the file, or
    the connected Studio). run(sources, place or None) -> the check's result."""
    DA = _DA()
    got, refusal = DA._sources(root, file, folder, max_scripts)
    if got is None:
        return refusal
    sources, origin, truncated, where = got
    if not sources:
        return dict(SX.answer(name, sources, origin, {"findings": []}), **where)
    place, nc = None, []
    if folder is None:
        place, refusal = _D2()._place(place_root, file, want)
        if place is None:
            return refusal
        nc = list(place.not_checked)
    res = run(sources, place)
    if res.get("empty"):
        out = SX.answer(name, sources, origin, {"findings": []}, truncated=truncated)
        out.update(ok=False, error=res.get("emptyWhy") or "nothing of its kind was found")
        out.update(where)
        return out
    out = SX.answer(name, sources, origin, res, truncated=truncated)
    if folder is not None:
        nc.append("the place itself: a folder holds scripts only (give file, or run with a Studio connected)")
    if nc:
        out["notChecked"] = nc
    out.update(where)
    return DA._severity_gate(out)


@_tool
def rbx_receipt_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check of every MarketplaceService.ProcessReceipt handler for what it answers Roblox before the purchase is kept. Findings, each with its script, line, kind, why and fix: receipt-multiple-handlers (ProcessReceipt set in more than one server script, or twice: only the last one set is called), receipt-no-handler (PromptProductPurchase is called and no server script sets ProcessReceipt), receipt-granted-before-save (a return of PurchaseGranted with no data store write - SetAsync, UpdateAsync, IncrementAsync - nor a call named save, persist, commit or flush, nor a call of a function of the script that writes, before it in the handler), receipt-no-not-processed (the handler, and the functions of its script it calls, never name NotProcessedYet), receipt-player-unchecked (GetPlayerByUserId's answer is not tested before the grant: nil for a buyer who left), receipt-save-result-ignored (the save runs in a pcall and PurchaseGranted is returned without testing its first result), receipt-no-purchase-id (the handler never reads the receipt's PurchaseId, so a receipt Roblox sends again is granted again), receipt-unknown-product-granted (a chain of ProductId == tests with no else, or an else that grants, followed by PurchaseGranted; or a table lookup by ProductId whose nil branch grants) and receipt-yield-unguarded (warn: wait, task.wait, WaitForChild, :Wait() before the grant and no Parent, IsDescendantOf or GetPlayerByUserId after it). A handler set to a module's function (ProcessReceipt = Store.processReceipt) is followed into the one ModuleScript function of that name among the scanned scripts. A LocalScript's handler is left out (rbx_context_audit's server-api-on-client). handlers lists each server handler with granted and notProcessedYet return counts, purchaseId and saves; sold lists the PromptProductPurchase calls. rbx_save_audit judges the save layer's memory fallback and game-pass grants; this judges the receipt's order. ok false on a finding that is not warned; a run whose scripts neither set ProcessReceipt nor sell a product fails, since nothing was checked; a run that read no scripts fails. Static (cannotSee): a handler is followed into its script's own functions by name, four calls deep; a session-locked save library is not read. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    return _scripts_only("rbx_receipt_audit", root, file, folder, max_scripts, S3.receipt_audit,
                         "no script sets ProcessReceipt or calls PromptProductPurchase in %d scripts: no receipt was "
                         "checked, which is not clean")


@_tool
def rbx_datastore_key_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check of the keys and store names a game's data store calls use. A key is the first argument of :GetAsync, :SetAsync, :UpdateAsync, :IncrementAsync or :RemoveAsync on a store (a local bound to GetDataStore or GetOrderedDataStore, a receiver named like a store, or any receiver in a script naming DataStoreService; HttpService and MemoryStore maps are left out), split into its parts: literals, numbers, a UserId, a player's Name (player.Name, plr.Name, LocalPlayer.Name...) or DisplayName, or unknown - through .., tostring, string.format, an interpolated string, and a local assigned in the same script (three steps). Findings, each with its script, line, kind, why and fix: key-from-name (a part is a player's Name or DisplayName: a rename loses the save), key-no-separator (warn: two non-literal parts side by side, so 1 .. 23 and 12 .. 3 are one key), key-too-long (the literal text alone over Roblox's 50 characters; warned when it can pass 50 with a UserId's 19 digits or a name's 20 characters), store-name-too-long (a literal store name over 50), store-name-dynamic (warn: a store name built at run time; a name in capitals such as STORE_NAME or Config.STORE_NAME is a constant), getdatastore-in-loop (warn) and getdatastore-per-call (info: GetDataStore inside a function, not in a pcall wrapper and not a getter that keeps it, x = x or ...). keys lists each key with its parts and maxLength (null when a part is unknown); stores each GetDataStore with its name. ok false on a finding that is not warned or info; a run that finds no data store call fails, since nothing was checked; a run that read no scripts fails. Static (cannotSee): a key passed in as an argument is unknown. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    return _scripts_only("rbx_datastore_key_audit", root, file, folder, max_scripts, S3.datastore_key_audit,
                         "no GetDataStore or keyed data store call was found in %d scripts: no key was checked, which "
                         "is not clean")


@_tool
def rbx_teleport_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check of every TeleportService call in a game's scripts - the read that goes with rbx_teleport_probe's run. A call is a :TeleportAsync, :ReserveServer, :TeleportToPrivateServer, :TeleportPartyAsync, :Teleport, :TeleportToPlaceInstance or :TeleportToSpawnByName on a local bound to GetService(\"TeleportService\") (or a chain naming it), and pcall(TeleportService.TeleportAsync, ...). Findings, each with its script, line, kind, why and fix: teleport-no-pcall (TeleportAsync, ReserveServer, TeleportToPrivateServer or TeleportPartyAsync - the calls that yield and raise - not inside a pcall or xpcall), teleport-no-retry (warn: no script connects TeleportInitFailed, or its handler starts no teleport again), teleport-legacy (warn: Teleport, TeleportToPlaceInstance, TeleportToPrivateServer, TeleportPartyAsync, TeleportToSpawnByName - TeleportAsync with TeleportOptions replaces them), teleport-data-trusted (warn: the teleport data a legacy call sends, or TeleportOptions:SetTeleportData's table, holds a key named like currency or owned items - Cash, Coins, Money, Gems, Gold, Robux, Points, XP, Level, Inventory, Items, Owned..., Pets, Stats, Balance, Diamonds, Tokens - which the player's client carries and can change) and teleport-data-read-trusted (warn: a place reads such a field from GetJoinData().TeleportData or GetLocalPlayerTeleportData). calls lists each call with pcall and legacy; initFailedHandlers counts the TeleportInitFailed connections. ok false on a finding that is not warned; a run with no teleport call and no TeleportData read fails, since nothing was checked; a run that read no scripts fails. Static (cannotSee): a pcall around a function that teleports is not followed. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    return _scripts_only("rbx_teleport_audit", root, file, folder, max_scripts, S3.teleport_audit,
                         "no TeleportService call or TeleportData read was found in %d scripts: no teleport was "
                         "checked, which is not clean")


@_tool
def rbx_leaderstats_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check that a game's leaderstats are made where the player list reads them and used by the names they are made with. Made: a local from Instance.new or :Clone() whose .Name is set to \"leaderstats\", and each local parented to it (Instance.new's second argument or .Parent) with its .Name; the place's instances named leaderstats (a template) and their children count too. Findings, each with its script (or the instance's path), line, kind, why and fix: leaderstats-on-client (a LocalScript, or a Script with RunContext Client, makes leaderstats: no other player sees it and the server never saves it), leaderstats-wrong-class (leaderstats made as a class that is not a Folder, Configuration, Model or value object, or a stat that is not a StringValue, IntValue, BoolValue, NumberValue, DoubleConstrainedValue or IntConstrainedValue - the classes Studio 0.748's own player-list core script reads), leaderstats-set-on-client (a client script sets a stat's .Value with =, +=, -=, *= or /=, through leaderstats.Stat, leaderstats:WaitForChild(\"Stat\") or a local bound to one: only that client sees the change) and stat-not-made (a stat name a script reads from leaderstats that no leaderstats in the scripts or the place makes; warned when some stat is named at run time). made lists each stat name with where it is made, inPlace the place's, makers each leaderstats made. ok false on a finding that is not warned; a run that names no leaderstats anywhere fails, since nothing was checked; a run that read no scripts fails. The place is read from the file, or from the connected Studio (query, as rbx_reference_audit reads it); with folder only the scripts are read (notChecked). Static (cannotSee): stats made from a table loop have computed names. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    DA = _DA()

    def run(sources, tree):
        r = S3.leaderstats_audit(sources, tree)
        if r.get("empty"):
            r["emptyWhy"] = ("no script names leaderstats and the place holds none, in %d scripts: no stat was checked, "
                             "which is not clean" % len(sources))
        return r
    return DA._severity_gate(DA._go("rbx_leaderstats_audit", root, file, folder, max_scripts, run,
                                    need={"whole": True}))


@_tool
def rbx_screen_flow_map(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a map of a game's GUI screens and what opens and closes each. A screen is every ScreenGui under StarterGui and each Frame, ScrollingFrame, CanvasGroup or ImageLabel that is a ScreenGui's direct child; shownAtStart is its Enabled (a ScreenGui) or Visible (a panel) as the place holds it. A write is a script's .Enabled = (a ScreenGui) or .Visible = (a panel) on a path it names - script, script.Parent, PlayerGui or StarterGui, :WaitForChild(\"X\"), :FindFirstChild(\"X\"), .X, a local bound to one - matched by path, or by a name only one screen has; = true opens, = false closes, = not ... toggles, anything else sets. Each write is credited to the button whose Activated, MouseButton1Click, MouseButton1Down, MouseButton1Up, MouseButton2Click or TouchTap handler reaches it (into the script's own functions by name, four calls deep), to another signal's handler, or to the script. screens lists each with openedBy, closedBy, toggledBy and setBy (script, line, button or signal); unresolved the writes that matched no screen (an element's Visible). Findings, all warn: screen-never-opened (hidden at start and nothing sets it shown), screen-never-closed (hidden at start, opened, and nothing sets it back) and screens-opened-together (one button's handler opens two screens neither inside the other). ok true with warn rows only; a place with no ScreenGui under StarterGui fails, and a run that read no scripts fails. The place is read from file, or from the connected Studio (query and read_many under StarterGui); there is no folder route, since the screens are the place's. Static (cannotSee): a screen reached through a table, a module function's argument or a tween is not seen. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl) - file needs no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    want = {"LayerCollector": ["Enabled"], "GuiObject": ["Visible"]}

    def run(sources, place):
        return S3.screen_flow_map(sources, place.rows if place is not None else [])
    return _with_gui_place("rbx_screen_flow_map", root, file, None, max_scripts, "StarterGui", want, run)


@_tool
def rbx_input_map(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: every input a game binds, read statically, with the clashes and the devices left out. An action is a ContextActionService:BindAction or BindActionAtPriority (its name, its touch-button argument and the Enum.KeyCode and Enum.UserInputType inputs it passes; inputs held in a variable are listed in unreadInputs), a branch of a UserInputService InputBegan, InputEnded or InputChanged handler whose condition names Enum.KeyCode.X or Enum.UserInputType.X (one action per condition; a script's handlers count as one binder), or an InputAction in the place with its InputBinding children's KeyCode. Findings, each with its script (an InputAction's path), line, kind, action, why and fix: input-bound-twice (warn: one KeyCode bound by two binders - two BindAction names, two scripts' handlers, an InputAction - whose winner is bind order and priority), input-no-gamepad (warn: an action with keyboard or mouse input and no ButtonX/ButtonY/.../DPad/Thumbstick KeyCode or Gamepad UserInputType) and input-no-touch (info: a script action with no touch button and no UserInputType.Touch). actions lists every action with via, inputs, gamepad and touch; inputs counts the binders of each KeyCode. rbx_controller_audit's play half reads the bound actions of a running client for gamepad reach; rbx_input_actions builds the input action system; this is the static map of all of them. ok true with warn and info rows only; a run that finds no action fails, and a run that read no scripts fails. InputBindings are read from file, or from the connected Studio (query and read_many); with folder only scripts are read (notChecked). Static (cannotSee): inputs from a settings table are not followed. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    want = {"InputBinding": ["KeyCode"]}

    def run(sources, place):
        bindings = None
        if place is not None:
            bindings = []
            for r in place.rows:
                if r["className"] != "InputBinding":
                    continue
                par = place.parent(r)
                bindings.append({"path": ".".join(r["path"]), "keyCode": r["props"].get("KeyCode"),
                                 "action": ".".join(par["path"]) if par is not None else ".".join(r["path"][:-1])})
        return S3.input_map(sources, bindings)
    return _with_gui_place("rbx_input_map", root, file, folder, max_scripts, "game", want, run)
