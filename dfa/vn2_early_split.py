"""vn2_average with training and validation episodes that end before the first test origin.

The first version validates on episodes that start in weeks 123-134 and are scored up to week 142, whereas the first test
origin is week 139. Here training episodes start in weeks 64-112 (scored up to week 120) and validation episodes in weeks
120-131 (scored up to week 139). Writes rev2/vn2.json.
"""
import vn2_common as common

common.episodes = lambda: {"train": list(range(64, 113)), "val": list(range(120, 132)), "test": list(range(139, 149)), "official": [common.T0]}
assert max(common.episodes()["val"]) + 8 <= min(common.episodes()["test"])
source = open("vn2_average.py", encoding="utf-8").read()
for old, new in [('"rev/vn2_base.json"', '"rev2/vn2_base.json"'), ('"rev/vn2.json"', '"rev2/vn2.json"'),
                 ('exec(compile(open("vn2_train.py", encoding="utf-8").read(),', 'exec(compile(open("vn2_train.py", encoding="utf-8").read().replace("t_end=126", "t_end=120"),')]:
    assert source.count(old) == 1, old
    source = source.replace(old, new)
exec(compile(source, "vn2_average.py", "exec"), {"__name__": "__main__", "__file__": "vn2_average.py"})
