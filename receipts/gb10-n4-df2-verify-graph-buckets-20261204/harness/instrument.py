from pathlib import Path

path = Path("zig/src/families/flashnext/cuda_window_graph.zig")
text = path.read_text()
anchor = "            if (a.clear) c.clear(gpa);"
assert text.count(anchor) == 1
text = text.replace(anchor, '''            const measured = K == SharedKey or K == RollbackKey or K == RollbackManyKey;
            const before = .{ c.captures, c.updates, c.replays, c.eagers, c.mended };
            var start: std.c.timespec = undefined;
            if (measured) _ = std.c.clock_gettime(.REALTIME, &start);
            defer if (measured) {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.REALTIME, &ts);
                const ns = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + ts.nsec;
                const name = if (K == SharedKey) "shared" else if (K == RollbackKey) "rollback" else "rollback_many";
                const rows = if (K == SharedKey) key.rows else 0;
                std.log.info("item99 graph start={d} t={d} kind={s} op={s} rows={d} captured={d} updated={d} replayed={d} eager={d} mended={d} off={d}", .{
                    @as(i64, @intCast(start.sec)) * 1_000_000_000 + start.nsec, ns, name, @tagName(a.op), rows,
                    c.captures - before[0], c.updates - before[1], c.replays - before[2], c.eagers - before[3], c.mended - before[4], @intFromBool(c.off),
                });
            };
''' + anchor)
path.write_text(text)
