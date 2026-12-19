import subprocess

NODE = "otel-control-plane"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=40).strip()
