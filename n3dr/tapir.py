"""Minimal Tapir HTTP client (stdlib only). Same pattern as Object Creator's archicad.py."""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

NAMESPACE = "TapirCommand"
PORTS = range(19723, 19744)


class TapirError(RuntimeError):
    pass


class Tapir:
    def __init__(self, port: Optional[int] = None, timeout: float = 60.0):
        self.timeout = timeout
        self.port = port or self._find_port()

    # -- transport -------------------------------------------------------
    def _raw(self, port: int, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    @classmethod
    def open_projects(cls) -> list[tuple[int, str]]:
        """[(port, project name)] of every running Archicad with Tapir."""
        def ask(p):
            try:
                t = cls(port=p, timeout=5)
                t._raw(p, {"command": "API.IsAlive"}, 0.4)
                return p, t.call("GetProjectInfo").get("projectName") or "(untitled)"
            except Exception:
                return None
        with ThreadPoolExecutor(len(PORTS)) as ex:           # a closed port costs 0.4 s: ask them all at once
            return [r for r in ex.map(ask, PORTS) if r]

    @classmethod
    def for_project(cls, name: str, timeout: float = 120.0) -> "Tapir":
        """The Archicad that has project <name> open. Chosen by name, never by port (GAPS 20)."""
        found = cls.open_projects()
        hit = [p for p, n in found if n == name]
        if len(hit) != 1:
            raise TapirError(f"{'no' if not hit else 'more than one'} open Archicad project named {name!r}; "
                             f"open now: {', '.join(n for _, n in found) or 'none'}")
        return cls(port=hit[0], timeout=timeout)

    def _find_port(self) -> int:
        found = self.open_projects()
        if not found:
            raise TapirError("No Archicad with Tapir found on ports 19723-19743")
        if len(found) > 1:                                   # never guess which project to touch
            raise TapirError(f"several Archicad projects are open ({', '.join(n for _, n in found)}): "
                             "name one with --project <name>")
        return found[0][0]

    def call(self, command: str, params: Optional[dict] = None) -> Any:
        """Run a Tapir command (e.g. 'Get3DGeometryOfElements')."""
        body = {"command": "API.ExecuteAddOnCommand", "parameters": {
            "addOnCommandId": {"commandNamespace": NAMESPACE, "commandName": command},
            "addOnCommandParameters": params or {}}}
        resp = self._raw(self.port, body, self.timeout)
        if not resp.get("succeeded", False):
            raise TapirError(f"{command}: {resp.get('error')}")
        out = resp["result"]["addOnCommandResponse"]
        if isinstance(out, dict) and out.get("success") is False:
            raise TapirError(f"{command}: {out.get('error')}")
        return out

    # -- helpers ----------------------------------------------------------
    def selected(self) -> list[dict]:
        return self.call("GetSelectedElements").get("elements", [])

    def geometry(self, element_ids: list[dict]) -> list[dict]:
        return self.call("Get3DGeometryOfElements", {"elements": element_ids})["geometries3D"]

    def details(self, element_ids: list[dict]) -> list[dict]:
        return self.call("GetDetailsOfElements", {"elements": element_ids})["detailsOfElements"]

    def profiles_of(self, details: list[dict]) -> dict:
        """{guid: profile} of the profiles that Profile Walls among these elements use: the section as it was drawn, not as
        the 3D body shows it after a neighbour has cut into it."""
        ids = sorted({d["details"]["profileId"]["guid"] for d in details if (d.get("details") or {}).get("profileId")})
        if not ids:
            return {}
        r = self.call("GetProfiles", {"attributeIds": [{"attributeId": {"guid": g}} for g in ids]})["profiles"]
        return {g: {"name": p["name"], "skins": p["skins"]} for g, p in zip(ids, r) if p.get("skins")}