"""Play one move through each local joint profile, without opening a browser."""
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
import server


def exercise(residual):
    command = ["powershell.exe", "-NoProfile", "-File", str(ROOT / "scripts/run_joint_candidate.ps1"),
               "-CheckOnly", "-NoOpen"]
    if residual:
        command.append("-Residual")
    config = json.loads(subprocess.check_output(command, text=True, timeout=30))
    args = config["ServerArguments"]
    expected = "nnue-joint-r8" if residual else "nnue-joint-direct"
    engine = ROOT / "build-study/Release/chess-engine-uci.exe"
    service = server.GameService(engine, 1, 32, Path(args[args.index("--nnue") + 1]),
                                 args[args.index("--default-profile") + 1])
    service.engine_time_ms = 120
    server.WebHandler.service = service
    try:
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.WebHandler) as http:
            worker = Thread(target=http.serve_forever, daemon=True)
            worker.start()
            try:
                for path, body in (("state", None), ("move", {"uci": "e2e4"}), ("engine-move", {})):
                    url = f"http://127.0.0.1:{http.server_port}/api/{path}"
                    request = Request(url, data=None if body is None else json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json"})
                    with urlopen(request, timeout=15) as response:
                        state = json.load(response)
                    if not state["engine"]["connected"] or state["engine"]["activeProfileId"] != expected:
                        raise RuntimeError("wrong active profile")
                if state["ply"] != 2 or state["turn"] != "white":
                    raise RuntimeError("expected a legal engine response")
                print(expected, state["fen"])
            finally:
                http.shutdown()
                worker.join()
    finally:
        service.close()


if __name__ == "__main__":
    for residual in (False, True):
        exercise(residual)
