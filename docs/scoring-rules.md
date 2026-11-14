# Submitting scores

A score is submitted with `POST /scores` and a JSON body with `player_name` and `score`.
The service checks the rules below before anything is saved.

## Player name rules

The player name is trimmed first: spaces at the start and the end are removed.
After trimming, the name must not be empty, otherwise the API answers with status 400.
A name can be at most 50 characters long. A longer name is rejected with status 400.

Player names are case-sensitive. "Alp" and "alp" are two different players with separate scores.

## Score rules

A score must be a whole number (an integer).
A negative score is not allowed and is rejected with status 400.
A score can be at most 2147483647, the largest signed 32-bit integer, which fits a Unity `int`.
A bigger score is rejected with status 400.

A score that is not an integer, such as the text "abc", a decimal number or a boolean (true or false),
is rejected with status 422 because the request body has the wrong type.

## What is stored

Every accepted submission is saved as its own row. Nothing is overwritten, so the full history of a player is kept.
The server creates the `created_at` timestamp in UTC. A client cannot send its own time.

A successful submission answers with status 201 and returns the trimmed `player_name`, the `score` and `created_at`.
