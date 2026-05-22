// Immersive detailed report loader
function showAnalysisDetail(analysisId) {
    const modal = document.getElementById('detailModal');
    if (!modal) return;
    
    // Clear previous details
    document.getElementById('modalVideoName').innerText = "Loading Report...";
    document.getElementById('modalTimeline').style.display = 'none';
    document.getElementById('modalVisualsScroller').innerHTML = `<p style="padding:1rem;color:var(--text-muted);">Retrieving visual reels...</p>`;
    document.getElementById('modalAlertCard').style.display = 'none';

    // Show modal overlay
    modal.style.display = 'flex';

    // Fetch dynamic JSON data
    fetch(`/api/analysis/detail/${analysisId}/`)
        .then(response => {
            if (!response.ok) throw new Error("Report fetch failed");
            return response.json();
        })
        .then(data => {
            // Update metadata
            document.getElementById('modalVideoName').innerText = data.video_name;
            document.getElementById('modalTimestamp').innerText = data.created_at;
            document.getElementById('modalDuration').innerText = data.analysis_duration + 's';
            
            // Set prediction badges
            const badgeEl = document.getElementById('modalBadge');
            badgeEl.className = 'badge';
            if (data.prediction_label === 'Violent') {
                badgeEl.classList.add('badge-violent');
                badgeEl.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Violent Incident';
            } else {
                badgeEl.classList.add('badge-nonviolent');
                badgeEl.innerHTML = '<i class="fas fa-check-circle"></i> Secure Area';
            }

            // Set probabilities
            document.getElementById('modalViolencePct').innerText = data.violence_probability + '%';
            document.getElementById('modalNonViolencePct').innerText = data.non_violence_probability + '%';
            
            // Set media source (supporting both standard videos and animated GIFs)
            const mediaContainer = document.getElementById('mediaContainer');
            if (mediaContainer) {
                const isGif = data.video_url.toLowerCase().endsWith('.gif');
                if (isGif) {
                    mediaContainer.innerHTML = `<img id="modalVideo" src="${data.video_url}" style="width:100%;height:auto;object-fit:contain;border-radius:8px;">`;
                } else {
                    mediaContainer.innerHTML = `<video id="modalVideo" controls muted loop style="width:100%;height:auto;object-fit:contain;"></video>`;
                    const videoPlayer = document.getElementById('modalVideo');
                    videoPlayer.src = data.video_url;
                    videoPlayer.load();
                }
            }

            // Set timeline threat marker if violent
            const timeline = document.getElementById('modalTimeline');
            if (data.prediction_label === 'Violent') {
                timeline.style.display = 'block';
                document.getElementById('modalThreatLevel').innerText = data.alert ? data.alert.threat_level : 'MEDIUM';
            }

            // Construct spatiotemporal frame-by-frame and flow reel
            const scroller = document.getElementById('modalVisualsScroller');
            scroller.innerHTML = '';
            
            if (data.visuals && data.visuals.length > 0) {
                data.visuals.forEach(visual => {
                    const item = document.createElement('div');
                    item.className = 'reel-item';
                    item.innerHTML = `
                        <div class="reel-images">
                            <div class="reel-img-wrapper rgb">
                                <img src="${visual.rgb_url}" alt="Raw Frame">
                                <span class="reel-label">RAW FRM</span>
                            </div>
                            <div class="reel-img-wrapper flow">
                                <img src="${visual.flow_url}" alt="Optical Flow">
                                <span class="reel-label">OPT FLOW</span>
                            </div>
                        </div>
                    `;
                    scroller.appendChild(item);
                });
            } else {
                scroller.innerHTML = `<p style="padding:1rem;color:var(--text-muted);">No frames extracted or saved for this analysis.</p>`;
            }

            // Bind alert updating settings card
            const alertCard = document.getElementById('modalAlertCard');
            if (data.alert) {
                alertCard.style.display = 'block';
                
                // Select active values
                document.getElementById('alertStatusSelect').value = data.alert.status;
                document.getElementById('alertNotesInput').value = data.alert.admin_notes;
                
                // Setup resolution submission
                const resolveBtn = document.getElementById('btnSaveAlertResolution');
                resolveBtn.onclick = function() {
                    const status = document.getElementById('alertStatusSelect').value;
                    const notes = document.getElementById('alertNotesInput').value;
                    
                    const formData = new FormData();
                    formData.append('status', status);
                    formData.append('admin_notes', notes);
                    
                    fetch(`/api/alert/resolve/${data.alert.id}/`, {
                        method: 'POST',
                        body: formData
                    })
                    .then(res => res.json())
                    .then(resData => {
                        if (resData.status === 'success') {
                            alert("Security alert updated successfully.");
                            // Reload matching row status in DOM if on history page
                            const tableRowStatus = document.getElementById(`row-alert-status-${analysisId}`);
                            if (tableRowStatus) {
                                tableRowStatus.innerText = status;
                            }
                            // Hide modal
                            closeModal();
                            // Optional refresh
                            location.reload();
                        } else {
                            alert("Failed to update security alert: " + resData.message);
                        }
                    });
                };
            }
        })
        .catch(err => {
            console.error("Error loading modal:", err);
            document.getElementById('modalVideoName').innerText = "Failed to load report details.";
        });
}

function closeModal() {
    const modal = document.getElementById('detailModal');
    if (modal) {
        modal.style.display = 'none';
        const videoEl = document.getElementById('modalVideo');
        if (videoEl && typeof videoEl.pause === 'function') {
            videoEl.pause();
        }
    }
}

// Drag and drop setup helper
function initDragAndDrop() {
    const zone = document.getElementById('uploadZone');
    const input = document.getElementById('videoInput');
    if (!zone || !input) return;

    zone.addEventListener('click', () => input.click());

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'var(--primary)';
        zone.style.background = 'rgba(139, 92, 246, 0.08)';
    });

    zone.addEventListener('dragleave', () => {
        zone.style.borderColor = 'rgba(139, 92, 246, 0.35)';
        zone.style.background = 'rgba(139, 92, 246, 0.02)';
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length > 0) {
            input.files = e.dataTransfer.files;
            document.getElementById('uploadForm').submit();
        }
    });

    input.addEventListener('change', () => {
        if (input.files.length > 0) {
            document.getElementById('uploadForm').submit();
        }
    });
}

// Progress Polling Controller
function runProgressPolling(analysisId) {
    const fill = document.getElementById('progressBarFill');
    const pct = document.getElementById('progressPercent');
    const status = document.getElementById('progressStatusText');
    if (!fill || !pct || !status) return;

    const interval = setInterval(() => {
        fetch(`/api/analysis/status/${analysisId}/`)
            .then(res => res.json())
            .then(data => {
                fill.style.width = data.progress + '%';
                pct.innerText = data.progress + '%';
                status.innerText = data.status_message;

                if (data.status === 'COMPLETED') {
                    clearInterval(interval);
                    status.innerHTML = `<span style="color:var(--success);font-weight:600;">Analysis Completed! Redirecting...</span>`;
                    setTimeout(() => {
                        window.location.href = '/history/';
                    }, 1000);
                } else if (data.status === 'FAILED') {
                    clearInterval(interval);
                    status.innerHTML = `<span style="color:var(--danger);font-weight:600;">Analysis Failed!</span>`;
                    alert("Error during model execution: " + data.status_message);
                }
            })
            .catch(err => {
                console.error("Polling error:", err);
            });
    }, 900);
}

// Initialization hooks
document.addEventListener('DOMContentLoaded', () => {
    initDragAndDrop();
});
