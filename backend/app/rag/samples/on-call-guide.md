# On-Call Guide

This guide is for engineers who carry the pager for the order platform.

## Rotation and handover

A shift lasts one week and starts on Tuesday at 11:00. The outgoing engineer writes a short summary of open problems and walks the next person through it. Swaps are arranged directly between engineers and recorded in the schedule.

## Severity levels

SEV1 means customers cannot buy anything or data is being lost. SEV2 means a major feature is broken but there is a workaround. SEV3 covers minor faults that can wait for office hours. When unsure, pick the higher level and lower it later.

## Response times

Acknowledge a SEV1 page within 5 minutes and a SEV2 page within 15 minutes, at any hour. If nobody reacts, the alert goes to the secondary engineer and then to the engineering manager after another ten minutes.

## Running an incident

The first responder is the incident lead until somebody else takes over explicitly. Open a channel named after the date, post an update every 30 minutes and keep a timeline. The lead coordinates and does not debug.

## Rolling back a release

Undo the most recent deployment first and investigate afterwards. Run `shipctl rollback --service orders` and watch the error rate for ten minutes. Database migrations are written so that the previous version keeps working, so they do not need to be reversed.

## Database failover

If the primary database is unreachable for more than two minutes, promote the replica with `dbctl promote replica-2`. Up to five seconds of recent writes may be missing. Afterwards compare the payment log with the orders table to find orphaned charges.

## Queue backlog

When messages pile up, first check whether consumers are running. Add workers with `shipctl scale workers=8`. Never purge a queue, since it holds paid orders that exist nowhere else yet.

## Talking to customers

Support publishes to the status page, not engineers. Give them plain facts: what is affected, since when and when the next update will come. Do not promise a time for the fix.

## After the incident

Write a review within five working days for every SEV1 and SEV2. Describe what happened and why it made sense at the time, without naming a culprit. Each action needs an owner and a date.

## Compensation

Carrying the pager earns 350 euros per week. Being woken between 22:00 and 07:00 gives you the following morning off. Public holidays count double.

## Useful dashboards

Start with `orders-overview`, then `payments-latency`. The service `svc-orders-01` handles checkout, `svc-orders-02` handles refunds and `svc-stock-01` handles inventory.
