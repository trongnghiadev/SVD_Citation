"""Chuyển tiếp TCP: cổng 8501 của container này -> ``<máy>:<cổng>`` (dùng trong ``_tat_mang.yaml``)."""
import asyncio
import sys

MAY, CONG = sys.argv[1], int(sys.argv[2])


async def chep(doc, ghi):
    try:
        while b := await doc.read(65536):
            ghi.write(b)
            await ghi.drain()
    except ConnectionError:
        pass
    finally:
        ghi.close()


async def noi(doc, ghi):
    try:
        d2, g2 = await asyncio.open_connection(MAY, CONG)
    except OSError:                       # demo chưa lên
        ghi.close()
        return
    await asyncio.gather(chep(doc, g2), chep(d2, ghi))


async def main():
    may_chu = await asyncio.start_server(noi, "0.0.0.0", 8501)
    await may_chu.serve_forever()


asyncio.run(main())
