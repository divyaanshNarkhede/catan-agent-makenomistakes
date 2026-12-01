"""Package an agent folder as a submission: a folder and a zip with agent.py at the top level.

    python -m mnm.tools.build_submission --src mnm/agent --name v1 [--weights mnm_value_lv2a.json]

Copies agent.py, every mnm_*.py helper and the weights file (renamed to mnm_value.json, the
agent's default) into mnm/submit/<name>/, then zips it to mnm/submit/<name>.zip. Rejects anything
compiled, since the rules refuse shared libraries and executables, and checks the import works.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import zipfile


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="mnm/agent")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default="mnm_value.json")
    ap.add_argument("--config", default=None,
                    help="JSON params baked into the package as mnm_config.json (read by Agent())")
    args = ap.parse_args(argv)
    out = os.path.join("mnm", "submit", args.name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    files = ["agent.py"] + sorted(
        os.path.basename(p) for pat in ("mnm_*.py", "mnm_open_weights*.json")
        for p in glob.glob(os.path.join(args.src, pat)))
    for f in files:
        shutil.copy(os.path.join(args.src, f), os.path.join(out, f))
    shutil.copy(os.path.join(args.src, args.weights), os.path.join(out, "mnm_value.json"))
    if args.config:
        import json
        cfg = json.loads(args.config)
        cfg.pop("weights", None)          # the package always ships its weights as mnm_value.json
        with open(os.path.join(out, "mnm_config.json"), "w") as fh:
            json.dump(cfg, fh)
    for f in os.listdir(out):
        assert not f.endswith((".so", ".pyd", ".dll", ".exe", ".pyc")), f
    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out)):
            z.write(os.path.join(out, f), arcname=f)
    # The agent must load from its own folder, as on the scoring machine.
    code = ("import os, sys; os.chdir(sys.argv[1]); sys.path.insert(0, '.');"
            "import importlib.util as u; s = u.spec_from_file_location('a', 'agent.py');"
            "m = u.module_from_spec(s); s.loader.exec_module(m); m.Agent(); print('loads ok')")
    subprocess.run([sys.executable, "-c", code, out], check=True)
    with zipfile.ZipFile(zpath) as z:
        print(f"{zpath}: {', '.join(z.namelist())}  ({os.path.getsize(zpath)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
