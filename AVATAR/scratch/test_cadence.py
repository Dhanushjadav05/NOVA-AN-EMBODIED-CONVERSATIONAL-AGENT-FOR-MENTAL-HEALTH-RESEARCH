import urllib.request
import json
import asyncio
import websockets

async def test_mouth_movement():
    resp = urllib.request.urlopen('http://localhost:9222/json')
    tabs = json.loads(resp.read())
    target = [t for t in tabs if 'participant-session' in t.get('url', '')][0]
    async with websockets.connect(target['webSocketDebuggerUrl'], max_size=10*1024*1024) as ws:
        # Run a cadence animation directly inside the browser page
        expr = """
        (() => {
            const iframe = document.querySelector("#nova-unity-viewport");
            const u = iframe.contentWindow.unityInstance;
            
            let count = 0;
            const emotions = ["smile", "neutral", "smile", "thoughtful", "smile", "neutral"];
            const interval = setInterval(() => {
                const em = emotions[count % emotions.length];
                u.SendMessage("ConversationManager", "SetEmotion", em);
                count++;
                if (count >= 20) {
                    clearInterval(interval);
                    u.SendMessage("ConversationManager", "SetEmotion", "neutral");
                }
            }, 120);
            return "Started 20-step cadence animation";
        })()
        """
        await ws.send(json.dumps({'id': 200, 'method': 'Runtime.evaluate', 'params': {'expression': expr, 'returnByValue': True}}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get('id') == 200:
                print('Cadence test started:', msg.get('result', {}).get('result', {}).get('value'))
                break

if __name__ == '__main__':
    asyncio.run(test_mouth_movement())
