#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""release_audit.py: find mbarrier arrives that can be issued while shared-memory loads are still in flight.

A TMA-filled stage may be refilled as soon as its mbarrier phase completes. The arrive (SASS `SYNCS.ARRIVE`) does not
wait for earlier ldmatrix / ld.shared (`LDSM`, `LDS`), so without a proxy fence the refill can overtake them. This script
follows both facts through the control flow of the SASS: which loads may still be in flight (a load, or the next load after
it, names one of six scoreboards in its scheduling bits, and later instructions list the scoreboards they wait for), and
whether a `FENCE.VIEW.ASYNC` stands on every path between a load and the arrive.

    release_audit.py <executable | object | cubin> [--function SUBSTRING] [--all]

Verdict per arrive that some shared-memory load can reach:
    PENDING     on some path a load is in flight and unfenced: wrong unless the producer fences after its empty wait
    unfenced    no load in flight, but no proxy fence on some path either: this SASS orders them, PTX does not
    fenced      a proxy fence stands on every path from a load to the arrive (listed with --all)
Arrives that signal something else than a stage release also show up: match the address with the source. The read-scoped
fence of CUDA 13.4 is one NOP that waits for scoreboards: an arrive behind it reads `unfenced` if every load had a
scoreboard to wait for, and PENDING if ptxas left one without (reference/measured.md section 11). A fence on the producer's
side and a release placed before the loads are not visible to this script. NVIDIA does not document the position of the
scheduling bits (high word: 46-48 write scoreboard, 52-57 wait mask); the script stops if no instruction ever waits for a
load. Needs cuobjdump on PATH. Exit status 1 if an arrive is PENDING.
"""
import argparse
import re
import subprocess
import sys

INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\* 0x[0-9a-f]{16} \*/")
HIGH_WORD = re.compile(r"^\s*/\* 0x([0-9a-f]{16}) \*/")


def functions(path):
    """Yield (name, [(address, guarded, opcode, branch target or None, write scoreboard or None, wait mask)])."""
    dump = subprocess.run(["cuobjdump", "-sass", path], capture_output=True, text=True)
    if dump.returncode or not dump.stdout:
        sys.exit(f"cuobjdump found no SASS in {path}: {dump.stderr.strip()}")
    text = dump.stdout
    name, code, half = None, [], None
    for line in text.splitlines():
        if m := re.match(r"\s*Function : (\S+)", line):
            if name:
                yield name, code
            name, code, half = m.group(1), [], None
        elif m := INSTRUCTION.match(line):
            half = int(m.group(1), 16), m.group(2)
        elif (m := HIGH_WORD.match(line)) and half:
            guard, op = re.match(r"(@\S+\s+)?(\S+)", half[1]).groups()
            target = re.search(r"0x([0-9a-f]+)$", half[1]) if re.match(r"(BRA|JMP)", op) else None
            high = int(m.group(1), 16)
            board = high >> 46 & 7
            guarded = bool(guard) or bool(target and "," in half[1])
            code.append((half[0], guarded, op, target and int(target.group(1), 16), None if board == 7 else board, high >> 52 & 0x3F))
            half = None
    if name:
        yield name, code


def audit(code):
    """Forward data flow. State: loads in flight as (scoreboard, address), and loads with no fence after them."""
    index = {ins[0]: i for i, ins in enumerate(code)}
    leaders = {0} | {index[ins[3]] for ins in code if ins[3] in index} | {i + 1 for i, ins in enumerate(code) if ins[3] is not None}
    state, work, result, waited = {0: (frozenset(), frozenset())}, [0], {}, set()
    while work:
        i = work.pop()
        inflight, unfenced = state[i]
        while i < len(code):
            address, guarded, op, target, board, mask = code[i]
            waited |= {load for b, load in inflight if b is not None and mask >> b & 1}
            inflight = frozenset((b, load) for b, load in inflight if b is None or not mask >> b & 1)
            if re.match(r"LDSM?(\.|$)", op):
                unfenced |= {address}
                # A load without a scoreboard is covered by the next one that has one: shared-memory loads finish in order.
                inflight |= {(None, address)}
                if board is not None:
                    inflight = frozenset((board if b is None else b, load) for b, load in inflight)
            elif op.startswith("FENCE.VIEW.ASYNC"):
                unfenced = frozenset()
            elif op.startswith("SYNCS.ARRIVE"):
                old = result.get(address, (op, frozenset(), frozenset(), False))
                flying = frozenset(load for _, load in inflight) & unfenced
                result[address] = op, old[1] | flying, old[2] | unfenced, True
            successors = []
            if target is not None and target in index:
                successors.append(index[target])
            if not (re.match(r"(BRA|JMP|EXIT|RET|BRX|KILL)", op) and not guarded) and (target is not None or i + 1 in leaders):
                successors.append(i + 1)
            for s in successors:
                if s < len(code):
                    old = state.get(s, (None, None))
                    new = (inflight, unfenced) if old[0] is None else (old[0] | inflight, old[1] | unfenced)
                    if new != old:
                        state[s] = new
                        work.append(s)
            if target is not None or i + 1 in leaders or (re.match(r"(EXIT|RET|BRX|KILL)", op) and not guarded):
                break
            i += 1
    return result, len(waited)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--function", default="", help="only functions whose name contains this")
    parser.add_argument("--all", action="store_true", help="list fenced arrives too")
    args = parser.parse_args()
    bad = loads = waited = 0
    for name, code in functions(args.file):
        if args.function not in name:
            continue
        arrives, seen = audit(code)
        loads += sum(bool(re.match(r"LDSM?(\.|$)", ins[2])) for ins in code)
        waited += seen
        rows = []
        for address, (op, flying, unfenced, _) in sorted(arrives.items()):
            rows.append((address, op, "PENDING" if flying else "unfenced" if unfenced else "fenced", flying or unfenced))
        count = {v: sum(r[2] == v for r in rows) for v in ("PENDING", "unfenced", "fenced")}
        bad += count["PENDING"]
        if rows:
            print(f"{name}\n  arrives: {count['PENDING']} PENDING, {count['unfenced']} unfenced, {count['fenced']} fenced or not reached by a load")
            for address, op, verdict, group in rows:
                if verdict != "fenced" or args.all:
                    print(f"  0x{address:05x} {op:30s} {verdict:9s}" + (f" loads: {len(group)}, last 0x{max(group):05x}" if group else ""))
    if loads and not waited:
        sys.exit("no instruction waits for a load: the scheduling bits are not where this script expects them")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
