import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
case = None
rows = []
cur = None
for line in text.splitlines():
    m = re.match(r"== case (\d+): (.*)", line)
    if m:
        case = (int(m.group(1)), m.group(2))
        continue
    m = re.match(r"-- maximal reconvergence (\S+)\s*, full quads (\S+)\s*, early tests (\S+)\s*, OpKill at the end (\S+)\s*, divergent work (\S+)\s*, control \(quad lane 3 helpers skip the probe\) (\S+)\s*, loop exec: (.*) \((\d+) draws\)", line)
    if m:
        cur = {"case": case, "mr": m.group(1), "fq": m.group(2), "early": m.group(3), "kill": m.group(4), "div": m.group(5), "ctrl": m.group(6), "exec": m.group(7), "draws": int(m.group(8))}
        rows.append(cur)
        continue
    if cur is None:
        continue
    m = re.search(r"live invocations (\d+), quads with a live lane (\d+), subgroups with a live lane (\d+), subgroup size (\d+)-(\d+)", line)
    if m:
        cur.update(live=int(m.group(1)), quads=int(m.group(2)), subgroups=int(m.group(3)), sgmin=int(m.group(4)), sgmax=int(m.group(5)))
    m = re.search(r"quads by live lanes 1/2/3/4: (\S+)", line)
    if m:
        h = [int(x) for x in m.group(1).split("/")]
        cur["partial"] = sum(h[:3])
    m = re.search(r"quads by lanes in subgroupBallot\(true\) 0/1/2/3/4: (\S+)", line)
    if m:
        cur["act"] = m.group(1)
    m = re.search(r"quads by lanes that answer a quad broadcast 0/1/2/3/4: (\S+)", line)
    if m:
        cur["vis"] = m.group(1)
    m = re.search(r"helper lanes in subgroupBallot\(true\) (\d+), helper lanes that answer a quad broadcast (\d+)", line)
    if m:
        cur.update(hb=int(m.group(1)), hv=int(m.group(2)))
    m = re.search(r"missing from: subgroupBallot\(true\) (\d+), QuadBallot\(true\) (\d+), quad broadcast (\d+)", line)
    if m:
        cur.update(ob=int(m.group(1)), oq=int(m.group(2)), ov=int(m.group(3)))
    m = re.search(r"2x2 pixel block: (\d+); live lanes missing from subgroupBallot\(true\): (\d+)", line)
    if m:
        cur.update(layout=int(m.group(1)), lna=int(m.group(2)))
    m = re.search(r"limit (\d+) of (\d+) \(bits left: helper (\d+), live (\d+)\); finished subgroups max (\d+) passes, mean ([\d.]+)", line)
    if m:
        cur.update(stuck=int(m.group(1)), maxp=int(m.group(5)), meanp=float(m.group(6)), left_h=int(m.group(3)), left_l=int(m.group(4)))
    m = re.search(r"live lanes: in a stuck subgroup (\d+), never matched (\d+), matched more than once (\d+)", line)
    if m:
        cur.update(stuck_live=int(m.group(1)), missed=int(m.group(2)), double=int(m.group(3)))

last = None
for r in rows:
    if r["case"] != last:
        last = r["case"]
        print(f"\n== case {last[0]}: {last[1]}")
        print("  MR  FQ  early kill div  ctrl exec                    draws  quads  partial  helpers(ballot/bcast)  missing(ballot/QB/bcast) layout stuck missed double maxpass")
    print(f"  {r['mr']:3} {r['fq']:3} {r['early']:5} {r['kill']:4} {r['div']:4} {r['ctrl']:4} {r['exec']:24} {r['draws']:5} {r['quads']:7} {r['partial']:7}  {r['hb']:>9}/{r['hv']:<9}   {r['ob']}/{r['oq']}/{r['ov']:<14} {r['layout']:6} {r['stuck']:5} {r['missed']:6} {r['double']:6} {r['maxp']:7}")

ctrl_rows = [r for r in rows if r["ctrl"] == "ON"]
rows = [r for r in rows if r["ctrl"] != "ON"]
for exec_name in sorted({r["exec"] for r in ctrl_rows}):
    sel = [r for r in ctrl_rows if r["exec"] == exec_name]
    print(f"\ncontrol rows (helpers at quad lane 3 skip the probe), loop exec: {exec_name}, rows {len(sel)}, draws {sum(r['draws'] for r in sel)}:")
    for key, label in [("quads", "quads"), ("partial", "partly covered quads"), ("ob", "quads missing a WQM lane from subgroupBallot(true)"), ("oq", "from QuadBallot(true)"), ("ov", "from quad broadcast"), ("subgroups", "subgroups"), ("stuck", "stuck subgroups"), ("left_h", "helper bits left at the cap"), ("left_l", "live bits left at the cap"), ("missed", "live lanes never matched"), ("double", "live lanes matched twice")]:
        print(f"  {label}: {sum(r[key] for r in sel)}")
    print(f"  max passes of finished subgroups: {max(r['maxp'] for r in sel)}")
total_quads = sum(r["quads"] for r in rows)
total_partial = sum(r["partial"] for r in rows)
print(f"\nall rows: {len(rows)}, draws {sum(r['draws'] for r in rows)}, quads with a live lane {total_quads}, of them partly covered {total_partial}")
for key, label in [("ob", "missing from subgroupBallot(true)"), ("oq", "missing from QuadBallot(true)"), ("ov", "missing from quad broadcast"), ("layout", "layout mismatches"), ("lna", "live lanes not in ballot"), ("stuck", "stuck subgroups"), ("missed", "live lanes never matched"), ("double", "live lanes matched twice")]:
    print(f"  {label}: {sum(r[key] for r in rows)}")
print(f"  helpers in ballot {sum(r['hb'] for r in rows)}, helpers answering broadcast {sum(r['hv'] for r in rows)}, live {sum(r['live'] for r in rows)}")
print(f"  subgroup sizes {min(r['sgmin'] for r in rows)}-{max(r['sgmax'] for r in rows)}, max passes {max(r['maxp'] for r in rows)}")
