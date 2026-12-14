"""Minimal Tapir HTTP client (stdlib only). Same pattern as Object Creator's archicad.py."""
from __future__ import annotations

import json
import urllib.request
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

    def _find_port(self) -> int:
        for p in PORTS:
            try:
                self._raw(p, {"command": "API.IsAlive"}, 0.4)
                return p
            except Exception:
                continue
        raise TapirError("No Archicad with Tapir found on ports 19723-19743")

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
