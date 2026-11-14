# API reference

## Endpoints

`GET /` is a health check. It returns a short message saying the API is running.

`POST /scores` submits a score and returns status 201.

`GET /leaderboard?top=10` returns the top players with their rank and best score.

`GET /players/{name}` returns the best score and the rank of one player.
If the player is unknown, the API answers with status 404.

`POST /ask` is the leaderboard assistant. The body is `{"question": "..."}`.
The response has an `answer`, a list of `sources` and a list of `tools_used`.

## Status codes

Status 201 means a score was saved.

Status 400 means a business rule was broken: an empty name, a name longer than 50 characters,
a negative score, or a score above 2147483647.

Status 404 means the requested player does not exist.

Status 422 means the request has the wrong shape or type, for example a text score, a boolean score,
a missing field, a `top` outside 1 to 100, or an empty question.

Status 503 means the language model service used by `/ask` is not available.
The other endpoints do not use a language model.

## Assistant limits

A question must have between 1 and 500 characters.
The assistant answers two kinds of questions. Questions about data, such as the top players or the rank of a player,
are answered with the live leaderboard. Questions about rules are answered from these documents.
If the documents do not contain the answer, the assistant says it does not know.
