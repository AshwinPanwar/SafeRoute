# Order Platform Release Notes

Releases are listed with the newest first. Patch releases contain fixes only.

## v2.4.0

Adds split shipments, so a large order can be sent in several parcels with separate tracking. Removes the old XML export. The image library is upgraded. The setting `label_format` must be present before you upgrade or the service will not start.

## v2.3.10

Fixes a memory leak in the stock sync worker that forced a restart roughly every three days.

## v2.3.2

Corrects rounding of tax on orders with more than one currency. Invoices issued between 3 and 9 May by the previous version may be off by one cent and do not need to be reissued.

## v2.3.1

Fixes duplicate charges when a shopper pressed Pay again after a timeout. The payment call now carries an idempotency key. Upgrade immediately if you run the version before it.

## v2.3.0

Introduces guest checkout and saved carts. Shoppers no longer need an account to place an order. Contains a known fault that can charge a card twice after a timeout.

## v2.2.4

Speeds up the product search page by caching facets for ten minutes. New products can therefore take up to ten minutes to appear.

## v2.2.0

Moves session data from the database to an in-memory store. Everyone is signed out once during the upgrade. Plan it for a quiet hour.

## v2.1.3

Fixes incorrect delivery estimates for islands and mountain regions. Transit times now come from the carrier and not from the fixed table.

## API deprecation schedule

Endpoints under `/v1/orders` stop working on 30 September. Use `/v2/orders`, which returns prices in minor units and replaces page numbers with cursors. Clients that still call the old path receive a `Sunset` header.
