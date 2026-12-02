mergeInto(LibraryManager.library, {
    NovaNotifyDashboard: function (eventTypePtr, payloadPtr) {
        var eventType = UTF8ToString(eventTypePtr);
        var payload = UTF8ToString(payloadPtr);
        try {
            if (window.parent && window.parent !== window && window.parent.onNovaUnityEvent) {
                window.parent.onNovaUnityEvent(eventType, payload);
            } else if (window.onNovaUnityEvent) {
                window.onNovaUnityEvent(eventType, payload);
            }
            var customEvt = new CustomEvent("NovaUnityEvent", {
                detail: { type: eventType, payload: payload }
            });
            window.dispatchEvent(customEvt);
        } catch (err) {
            console.warn("[NovaBridge.jslib] Failed to send event to dashboard:", err);
        }
    },

    SetupRpm: function (partnerPtr, targetGameObjectNamePtr) {
        var partner = UTF8ToString(partnerPtr);
        var targetGameObjectName = UTF8ToString(targetGameObjectNamePtr);
        console.log("[RpmWebGL] SetupRpm called: partner=" + partner + ", target=" + targetGameObjectName);
    },

    ShowReadyPlayerMeFrame: function () {
        console.log("[RpmWebGL] ShowReadyPlayerMeFrame called");
    },

    HideReadyPlayerMeFrame: function () {
        console.log("[RpmWebGL] HideReadyPlayerMeFrame called");
    },

    ReloadUrl: function (urlPtr) {
        var url = UTF8ToString(urlPtr);
        console.log("[RpmWebGL] ReloadUrl called: " + url);
    }
});
