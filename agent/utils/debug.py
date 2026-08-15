import os

DEBUG = os.getenv("DEBUG") == "1"


def dprint(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)
