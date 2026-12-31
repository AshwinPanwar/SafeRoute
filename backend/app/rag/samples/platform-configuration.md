# Platform Configuration Reference

Settings are read from `config/orders.yaml` when the service starts. Changes need a restart unless noted otherwise.

## Checkout settings

| Key | Default | Meaning |
|---|---|---|
| `checkout_session_ttl` | 1800 | Seconds before an idle session ends |
| `checkout_max_items` | 60 | Most lines allowed in one cart |
| `guest_checkout_enabled` | true | Lets shoppers order without an account |

## Retry settings

`retry_max_attempts` defaults to 4 and `retry_base_delay_ms` to 200. Delays double after each failure and include random jitter. Raising the number of attempts above 6 can overload a service that is already struggling.

## Timeout settings

`payment_timeout_ms` is 8000 because banks can be slow. `carrier_timeout_ms` is 3000. `stock_timeout_ms` is 500. A timeout is not proof that the other side did nothing, so look up the result before repeating a payment.

## Database pool

`db_pool_max` is 40 connections per instance and `db_pool_min` is 5. The server accepts 400 connections in total. Before adding instances, check that the product of instances and `db_pool_max` stays below that figure.

## Label printing

`label_format` accepts `zpl`, `pdf` or `png`. Thermal printers in the warehouse need `zpl`. There is no default since v2.4.0, and the service refuses to start without a value.

## Feature flags

Flags live in `config/flags.yaml` and reload every 30 seconds without a restart. Remove a flag within two months of full rollout. `split_shipments` and `new_tax_engine` are currently active for all customers.

## Logging

`log_level` can be `debug`, `info`, `warning` or `error`. Never leave `debug` on in production, since it writes customer addresses to disk. `log_sample_rate` keeps one in every N successful requests and all failures.

## Rate limits

Partners may send 600 requests per minute with bursts of 50. The limit is set by `partner_rpm`. Exceeding it returns status 429 with a `Retry-After` header. Internal services are not limited.

## Example file

```yaml
service: orders
checkout_session_ttl: 1800
retry_max_attempts: 4
label_format: zpl
partner_rpm: 600
```

## Secrets

Passwords and keys never belong in the YAML files. Reference them as `vault://orders/name`. The service reads a secret again when it receives the HUP signal, so a rotation does not need downtime.
