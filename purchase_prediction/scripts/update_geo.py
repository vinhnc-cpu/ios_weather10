"""
Update ios_weather10_user_device_geo from raw GA4 table for a given date.
Usage: python3 scripts/update_geo.py --date 2026-08-04
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD
from clickhouse_driver import Client

GEO_SQL = """
INSERT INTO ios_weather10.ios_weather10_user_device_geo
(user_pseudo_id, event_date, total_events,
 device_hardware_model, language, os_version, country, continent)
SELECT
    user_pseudo_id,
    event_date,
    count()                                                    AS total_events,
    argMax(device.mobile_os_hardware_model, event_timestamp)   AS device_hardware_model,
    argMax(device.language,                 event_timestamp)   AS language,
    argMax(device.operating_system_version, event_timestamp)   AS os_version,
    argMax(geo.country,                     event_timestamp)   AS country,
    argMax(geo.continent,                   event_timestamp)   AS continent
FROM ios_weather10.ios_weather10_ga4_raw
WHERE event_date = toDate('{date}')
GROUP BY user_pseudo_id, event_date
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    client.execute(GEO_SQL.format(date=args.date))

    count = client.execute(
        f"SELECT count() FROM ios_weather10.ios_weather10_user_device_geo "
        f"WHERE event_date = toDate('{args.date}')"
    )[0][0]
    print(f"  geo rows for {args.date}: {count:,}")


if __name__ == "__main__":
    main()
