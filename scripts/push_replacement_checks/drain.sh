#!/bin/bash
# Lets a collector's attempts finish, then returns so that its job can be stopped. usage: drain.sh SCHEDULER_PID
kill -STOP $1
workers() { ps --ppid $1 -o pid=,args= | grep spawn_main | awk '{print $1}'; }
for i in $(seq 180); do
  busy=0
  for w in $(workers $1); do
    [ "$(ps -o stat= -p $w | cut -c1)" = R ] && busy=1
  done
  [ $busy = 0 ] && sleep 3 && idle=1 && for w in $(workers $1); do [ "$(ps -o stat= -p $w | cut -c1)" = R ] && idle=0; done
  [ "$busy$idle" = 01 ] && break
  sleep 5
done
kill -CONT $1; sleep 4; kill -STOP $1
echo "$(date) drained $1"
