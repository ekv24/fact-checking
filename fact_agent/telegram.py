import asyncio
from itertools import zip_longest
from pathlib import Path

from telethon import TelegramClient, errors, types

from .contracts import Candidate, SearchResult


class Telegram:
    def __init__(self, api_id, api_hash, channels, approved_ids):
        self.api_id = api_id
        self.api_hash = api_hash
        self.channels = channels
        self.approved_ids = approved_ids
        self.client = None
        self.flood_wait = None

    def make_client(self):
        if not (self.api_id and self.api_hash):
            raise ValueError("telegram_not_configured")
        path = Path(".telegram/user")
        path.parent.mkdir(exist_ok=True)
        return TelegramClient(str(path), int(self.api_id), self.api_hash, receive_updates=False,
                              request_retries=0, connection_retries=0, flood_sleep_threshold=0)

    async def close(self):
        if self.client is not None:
            await self.client.disconnect()

    async def search(self, queries, limit, seen):
        result = SearchResult()

        def blocked(status):
            for name in self.channels or [None]:
                result.steps.append({"branch": "telegram", "channel": name, "status": status})
            return result

        if not self.channels:
            return blocked("not_configured")
        if not self.approved_ids:
            return blocked("policy_blocked")
        if not (self.api_id and self.api_hash):
            return blocked("not_configured")
        if self.flood_wait:
            return blocked("rate_limited")
        try:
            if self.client is None:
                self.client = self.make_client()
            if not self.client.is_connected():
                await asyncio.wait_for(self.client.connect(), 20)
            if not await asyncio.wait_for(self.client.is_user_authorized(), 20):
                return blocked("login_required")
        except (ValueError, OSError, errors.RPCError):
            return blocked("connection_error")

        groups = []
        for name in self.channels:
            posts = []
            groups.append(posts)
            step = {"branch": "telegram", "channel": name}
            if self.flood_wait:
                result.steps.append(dict(step, status="rate_limited", retry_after=self.flood_wait))
                continue
            try:
                peer = await asyncio.wait_for(self.client.get_entity(name), 20)
                if not isinstance(peer, types.Channel) or not peer.broadcast:
                    result.steps.append(dict(step, status="not_a_channel"))
                    continue
                if str(peer.id) not in self.approved_ids:
                    result.steps.append(dict(step, status="policy_blocked"))
                    continue
                for query in queries:
                    step = dict(step, query=query)
                    messages = await asyncio.wait_for(
                        self.client.get_messages(peer, search=query, limit=5), 30)
                    hits = []
                    skipped_forwards = 0
                    for msg in messages:
                        if msg.fwd_from:
                            origin = getattr(msg.fwd_from.from_id, "channel_id", None)
                            if str(origin) not in self.approved_ids:
                                skipped_forwards += 1
                                continue
                        if not msg.message:
                            continue
                        key = f"tg:{peer.id}:{msg.id}"
                        hits.append(key)
                        posts.append(Candidate(id=key, source_id=f"tg:{peer.id}",
                                               url=f"https://t.me/{name}/{msg.id}", text=msg.message[:5000],
                                               published_at=msg.date.isoformat(),
                                               edited_at=msg.edit_date.isoformat() if msg.edit_date else None,
                                               forwarded=bool(msg.fwd_from)))
                    status = "ok" if hits else "empty"
                    if skipped_forwards:
                        status = "policy_blocked"
                    result.steps.append(dict(step, status=status, matched=hits,
                                             skipped_forwards=skipped_forwards))
            except errors.FloodWaitError as exc:
                self.flood_wait = exc.seconds
                result.steps.append(dict(step, status="rate_limited", retry_after=exc.seconds))
            except (errors.RPCError, ValueError, OSError):
                result.steps.append(dict(step, status="channel_unavailable"))
        for row in zip_longest(*groups):
            for post in row:
                if post and post.id not in seen:
                    seen.add(post.id)
                    result.candidates.append(post)
                    if len(result.candidates) == limit:
                        return result
        return result
