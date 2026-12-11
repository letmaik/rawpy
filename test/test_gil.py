"""
Test that opening a file does not block other Python threads.
"""
from __future__ import division, print_function, absolute_import

import os
import subprocess
import sys
import pytest

# Runs in a child interpreter, because an open that holds the GIL would
# freeze the test process itself. Opening a FIFO for reading blocks until
# it has a writer, and the non-blocking writer open below succeeds only
# once the reader thread is inside open(). The main thread therefore
# exits only if it kept running while LibRaw was blocked opening the file.
_PROBE = """
import errno, os, sys, threading, time
import rawpy

fifo = sys.argv[1]
os.mkfifo(fifo)

def read():
    try:
        rawpy.imread(fifo)
    except Exception:
        pass

threading.Thread(target=read, daemon=True).start()
while True:
    try:
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    except OSError as error:
        if error.errno != errno.ENXIO:
            raise
        time.sleep(0.02)
        continue
    os._exit(0)
"""


@pytest.mark.skipif(sys.platform == 'win32', reason='requires a FIFO')
def test_open_file_releases_gil(tmp_path):
    fifo = os.path.join(str(tmp_path), 'blocked.NEF')
    try:
        subprocess.run([sys.executable, '-c', _PROBE, fifo], check=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail('rawpy.imread() held the GIL while LibRaw opened the file')
