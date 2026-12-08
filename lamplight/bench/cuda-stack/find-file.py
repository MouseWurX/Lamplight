# Prints a download URL for the first file in a Hugging Face model repo whose path contains every given piece
# (case ignored), or nothing.  usage: find-file.py <repo> <piece> [piece...]
import json, sys, urllib.request
repo, pieces = sys.argv[1], [p.lower() for p in sys.argv[2:]]
try:
    with urllib.request.urlopen("https://huggingface.co/api/models/%s/tree/main?recursive=true" % repo, timeout=30) as r:
        tree = json.load(r)
except Exception as e:
    print("find-file: %s" % e, file=sys.stderr); sys.exit(0)
for f in tree:
    p = f.get("path", "")
    if f.get("type") == "file" and all(x in p.lower() for x in pieces):
        print("https://huggingface.co/%s/resolve/main/%s" % (repo, p)); break
