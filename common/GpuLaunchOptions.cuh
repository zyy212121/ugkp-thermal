#pragma once

enum class MomentPayload { momentsOnly, gatherSurvivors, indexedSurvivors };
enum class MomentRecovery { completeHere, deferToAdvance };
struct SegmentedMomentOptions
{
    MomentPayload payload;
    MomentRecovery recovery;
};
