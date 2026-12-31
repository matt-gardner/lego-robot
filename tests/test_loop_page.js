const {test} = require("node:test");
const assert = require("node:assert/strict");
const {loopMean, loopPerPlay, loopTip} = require("../src/so101/dashboard/loop.js");

const round = (number, played, succeeded, empty) => ({round: number, step: 40 * number, plays: played, commands: played ? {place: {played, succeeded, empty_closings_a_play: empty}} : {}});

test("the thick line averages the last rounds by their attempts, not by the round", () => {
  const rounds = [round(1, 10, 0, 1), round(2, 30, 30, 3), round(3, 0), round(4, 10, 5, 1)];
  assert.deepEqual(loopMean(rounds, "place", "succeeded", "played", 2), [[1, 0], [2, .75], [4, .875]]);  // Round 3 had no place.
  assert.deepEqual(loopPerPlay(rounds, "place", "empty_closings_a_play", 2), [[1, 1], [2, 2.5], [4, 2.5]]);
  assert.deepEqual(loopMean(rounds, "grasp", "succeeded"), []);
});

test("a round's tip gives the counts", () => {
  assert.equal(loopTip(round(2, 30, 12, 3)), "round 2, after 80 steps\nplace: 12 of 30");
});
