"""Encode AIE2P TileControl reads and validate fixed-length DMA replies."""


def odd_parity(word):
    if not 0 <= word < 1 << 31:
        raise ValueError("packet fields must leave bit 31 clear")
    return word | (((word.bit_count() ^ 1) & 1) << 31)


def read_request(address, words, *, request_id, reply_id):
    """Return a packet header and a TileControl read word.

    The address is local to the destination tile. The response is the header
    followed by one to four words. The caller configures routing and DMA.
    """
    if not 0 <= address < 1 << 20 or address % 4:
        raise ValueError("the tile register address must be aligned and fit in 20 bits")
    if not 1 <= words <= 4:
        raise ValueError("TileControl read length must be one to four words")
    if not (0 <= request_id < 32 and 0 <= reply_id < 32):
        raise ValueError("packet IDs must fit in five bits")
    if address + 4 * (words - 1) >= 1 << 20:
        raise ValueError("the read would cross the local address space")
    return odd_parity(request_id), odd_parity(address | (words - 1) << 20 | 1 << 22 | reply_id << 24)


def decode_reply(payload, words, *, reply_id, canary):
    """Check the echoed ID, header parity and the untouched DMA guard words."""
    if not 1 <= words <= 4 or not 0 <= reply_id < 32:
        raise ValueError("reply length or ID out of range")
    if len(payload) < words + 1:
        raise ValueError("truncated TileControl response")
    header = int(payload[0])
    if not 0 <= header < 1 << 32 or header & 31 != reply_id or not header.bit_count() & 1:
        raise ValueError(f"invalid TileControl header 0x{header:08x}")
    if any(int(word) != canary for word in payload[words + 1:]):
        raise ValueError("TileControl DMA wrote beyond the expected response")
    return tuple(int(word) for word in payload[1:words + 1])
