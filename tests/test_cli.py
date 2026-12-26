import subprocess


def test_help():
    subprocess.run(["whos-that-dot", "--help"], check=True)
