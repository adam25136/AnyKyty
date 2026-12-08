# kyty

## add Functional

- [REWIND without the label drain](../../../core/kyty/graphics/guest_gpu/graphicsRun.cpp) (kyty) - a `REWIND` whose valid bit is set passes without waiting for the pending label once the label write is recorded, every earlier operation whose guest writes are not tracked has been recorded, and nothing pending or GPU-written overlaps the packets the command processor reads next. The device-address check and the parent-buffer range check have no test yet. Closes when: both checks have a regression test.
