# kyty

## add Functional

- [REWIND without the label drain](../../../core/kyty/graphics/guest_gpu/graphicsRun.cpp) (kyty) - a `REWIND` whose valid bit is set passes without waiting for the pending label once the label write is recorded and nothing pending or GPU-written overlaps the packets the command processor reads next. Two writers of those packets are not seen: a dispatch issued after the label wait and before the `REWIND` (it is not recorded yet), and a deferred write into the command buffer of a later submission (a new submission's first buffer has no fetch check). The device-address check and the parent-buffer range check have no test yet. Closes when: both writers are checked before the pass, or measured that no title writes its command packets that way.
