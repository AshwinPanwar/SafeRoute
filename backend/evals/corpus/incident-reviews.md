# Incident Reviews

## INC-118 Checkout outage in March

Shoppers could not pay for 47 minutes. An expired certificate on the payment proxy broke every connection. Monitoring checked only the public website and not the proxy. Certificates now renew automatically and alert 21 days before they expire.

## INC-181 Duplicate charges in April

Around 310 cards were charged twice after shoppers pressed the button again during a slow response. All of them were refunded within a day. The fix shipped in the next patch release.

## INC-124 Stock figures frozen

The stock sync stopped without raising an alarm, and 86 orders were accepted for items that had sold out. A memory leak had made the worker unresponsive while its health check still passed. The check now looks at the age of the last message.

## INC-131 Search page errors

A new index was built during the day and used up the database's disk bandwidth. Search failed for 12 minutes. Index builds are now scheduled at night with a lower priority.

## INC-137 Wrong prices shown

A promotion ended, but a cache kept old prices for two hours. The company honoured the lower price for 1,140 orders. Price changes now clear the cache.

## INC-142 Leaked partner key

A partner committed an API key to a public repository. It was revoked 25 minutes after a scanner reported it. No unusual traffic was found. Partner keys are now limited to known addresses.

## INC-150 Labels printed for the wrong carrier

A configuration change swapped two carrier names. The warehouse noticed after 95 parcels. The labels were reprinted and shipping slipped by one day. Carrier settings now need a second reviewer.
