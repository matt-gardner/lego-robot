# Option D: simpler noise (design only, no code yet)

Jan 2 2027. To be built only if Matt says yes.

**Aim.** Make the outcome of a try depend on far fewer random numbers, so that each success or failure says more about each of them.

## Which random numbers there are now

The model turns noise into a plan in 10 denoising steps. In learning runs we add fresh noise at every step, to every row of the plan and every value, independently. For one decision (16 rows are carried out) the likelihood covers about 9 x 16 x 32 + 16 x 6, roughly 4,700 random numbers. Besides them there is the starting noise, which also changes the plan but earns no credit.

## What D changes

1. **Noise once, on the finished plan.** All 10 denoising steps run without added noise. Then one random offset is added to the six joint values of the 16 rows carried out: 96 numbers instead of about 4,700.
2. **Smooth in time.** Neighbouring rows get similar offsets (a fixed covariance over the 16 rows, for example with a width of about 0.15 s, plus a small independent part). So a try differs by a slightly different movement, not by trembling. The covariance keeps full rank; otherwise the likelihood would not exist.
3. **Same starting noise for all 8 tries of a task** at the same decision number. It is then no longer a source of luck within a task, at least until the tries drift apart.

## How the likelihood stays exact

Given the picture, the state and the starting noise, the finished plan m is a fixed function of the weights. What is carried out is a = m + offset, so a is normally distributed around m with a known, fixed covariance C:

log p(a) = -1/2 (a - m)^T C^-1 (a - m) + constant

- While playing we store a, m and the starting noise. For the new weights we compute m again from the same starting noise. The ratio of old and new probability is exact, and the clip works as now.
- Only the 16 rows carried out count. That is exact because a row of the plan attends only to earlier rows, as now.
- **The price:** the gradient has to go back through all 10 denoising steps in a chain, not step by step as now. This can be done exactly with the memory of one step: store the 10 intermediate plans, then go backwards and recompute each step. Time should be similar to now, because there are 10 backward steps today too. To be measured.

## What has to be chosen

- **Size of the offset:** set so that the hand strays as far as it does today (same mean distance in mm after 0.5 s). Larger only if that succeeds as often.
- **Jaw:** its own, smaller size, so that noise doesn't open a closed hand.

## How the trial is judged, fixed beforehand

One round of play with the current weights, nothing learned from it: the same 20 tasks x 8 tries with today's noise and with D. About 12 minutes of play each. This needs a pause of the run of about 25 minutes, so it needs a yes.

1. **Playing:** success no more than 10 points below today's noise, and at least as many tasks with mixed outcomes, less 2.
2. **Known cause:** the same test as for B, learning from all decisions. D passes if its gradient points along the true direction at least 1.5 times as much as with today's noise.
3. **Real outcomes:** do 4 tries against 4 of the same task agree beyond chance? Reported, but not required; one round may be too little to show it.

If 1 and 2 hold, D goes into the run at a boundary, and the fixed test decides as before. If not, it is dropped.

## What could go wrong

- Fewer random numbers also mean fewer kinds of variation. If success needs something the smooth offset can't do, such as a different grasp, D won't find it.
- The gain can't be read off from 4,700 against 96. Many of today's random numbers hardly move the robot, and how much they blur the gradient is exactly what the trial measures.
- A new likelihood is easy to get subtly wrong. Before any play, two checks: the gradient against finite differences on a small model, and the ratio exactly 1 at unchanged weights.
