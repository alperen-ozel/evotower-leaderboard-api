# Limits and frequently asked questions

## What is the leaderboard for

The API is designed for EvoTower, a Unity mobile game that is still in development.
No game build calls the API yet.

## Is there a weekly or daily leaderboard

No. There is only one all-time leaderboard. A filter by period is not implemented.

## Can a score be deleted or changed

No. The API has no endpoint to delete or edit a score. Scores are only added.

## Is there authentication

No. The API does not check who sends a score. There is no login, no API key and no rate limit.

## Where is the data stored

Scores are stored in a SQLite database file, `scores.db`. The table is called `scores`
and has the columns `id`, `player_name`, `score` and `created_at`.

## Can I see the history of a player

All submitted scores are stored, so the history exists in the database,
but there is no endpoint that returns it. The API only exposes the best score and the rank.

## Can the assistant change data

No. The assistant can only read the leaderboard. It cannot submit, edit or delete scores.
