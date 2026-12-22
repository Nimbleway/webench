"""litellm as webench loads it."""

import subprocess
import sys

# A fresh process: litellm is imported once per process, and a test process has it already.
THREADS_IMPORT = """
import sys
import threading
import time
from webench import llm

first = threading.Thread(target=llm.import_litellm_offline)
first.start()
while "litellm" not in sys.modules:  # the first thread's import has begun, not finished
    time.sleep(0.001)
print(hasattr(llm.import_litellm_offline(), "completion"))
first.join()
"""


def test_a_thread_importing_litellm_while_another_does_gets_the_whole_module() -> None:
    done = subprocess.run([sys.executable, "-c", THREADS_IMPORT], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "True"
