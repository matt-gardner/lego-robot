"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const {beginning, duration, moveWords, roundTime, sentence, startName, tick, total} = require("../src/so101/dashboard/rl.js");

test("the state is said in plain words", () => {
  const data = {rounds: 100, groups: 16, each: 8, now: {round: 3, attempts: Array(57).fill({})}};
  assert.equal(sentence({...data, state: "practising"}), "Round 3 of 100: practising, 57 of 128 attempts done");
  assert.equal(sentence({...data, state: "testing", testing: {done: 4, total: 106}}), "Testing on validation piles: 4 of 106 attempts done");
  assert.equal(sentence({state: "error", now: null}), "Not running: error");
});

test("starts, sums and times", () => {
  assert.equal(startName("grasp 2.5 s before, 10 mm beside"), "2.5 s before gripping, 10 mm off target");
  assert.equal(startName("grasp whole"), "whole grasp from the beginning");
  assert.equal(beginning({held: true, before_s: -4.6}, true), "already in the hand");
  assert.equal(beginning({held: false, before_s: 2.5}, true), "2.5 s before gripping");
  assert.equal(beginning({held: false, before_s: 1.5, command: "push"}, true), "1.5 s before its last stroke");
  assert.equal(beginning({held: false, before_s: null}, true), "from rest");
  assert.equal(moveWords({update: 23, text: "rest -> 3.5 (19 of 64)"}), "round 23: more assistance, after 19 of 64");
  assert.equal(moveWords({update: 30, text: "2.5 -> 3.5 (52 of 64)"}), "round 30: less assistance, after 52 of 64");
  assert.equal(moveWords(null), "not moved yet");
  assert.deepEqual(total({a: {successes: 1, episodes: 4}, b: {successes: 2, episodes: 6}}), [3, 10]);
  assert.equal(duration(3900), "1 h 5 min");
  assert.equal(duration(null), "—");
  assert.equal(roundTime([{seconds: 600}, {seconds: 400}, {seconds: 420}]), 420);  // One slow round does not count.
});

test("chart lines fall on round numbers", () => {
  assert.deepEqual([1, 2.6, .53, 11, 9].map(highest => Number(tick(highest).toPrecision(3))), [.25, 1, .2, 5, 2.5]);
});
