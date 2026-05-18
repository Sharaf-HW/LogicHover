const BACKEND_URL = "http://localhost:8000";

async function loadGraph() {
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("session_id") || "global";
    const userType = params.get("user_type") || "researcher";

    const statusEl = document.getElementById("lh-graph-status");

    try {
        const response = await fetch(`${BACKEND_URL}/api/knowledge-graph`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId, user_type: userType })
        });
        if (!response.ok) throw new Error("Failed to extract graph");
        const data = await response.json();

        if (data.error || !data.nodes || data.nodes.length === 0) {
            statusEl.textContent = data.error || "Not enough memory data to build a graph.";
            return;
        }

        statusEl.textContent = `Generated ${data.nodes.length} nodes and ${data.edges.length} connections.`;
        renderGraph(data);

    } catch (e) {
        statusEl.textContent = e.message;
        statusEl.style.color = "#ef4444";
    }
}

function renderGraph(graphData) {
    const width = window.innerWidth;
    const height = window.innerHeight;

    const svg = d3.select("#lh-graph-container").append("svg")
        .attr("width", width)
        .attr("height", height);

    svg.append("defs").append("marker")
        .attr("id", "arrowhead")
        .attr("viewBox", "-0 -5 10 10")
        .attr("refX", 20)
        .attr("refY", 0)
        .attr("orient", "auto")
        .attr("markerWidth", 8)
        .attr("markerHeight", 8)
        .attr("xoverflow", "visible")
        .append("svg:path")
        .attr("d", "M 0,-5 L 10 ,0 L 0,5")
        .attr("fill", "#0f3460")
        .style("stroke", "none");

    const simulation = d3.forceSimulation(graphData.nodes)
        .force("link", d3.forceLink(graphData.edges).id(d => d.id).distance(150))
        .force("charge", d3.forceManyBody().strength(-400))
        .force("center", d3.forceCenter(width / 2, height / 2));

    const link = svg.append("g")
        .attr("class", "links")
        .selectAll("line")
        .data(graphData.edges)
        .enter().append("line")
        .attr("class", "link")
        .attr("marker-end", "url(#arrowhead)");

    const edgeLabels = svg.append("g")
        .attr("class", "edge-labels")
        .selectAll("text")
        .data(graphData.edges)
        .enter().append("text")
        .attr("class", "link-label")
        .text(d => d.relation);

    const node = svg.append("g")
        .attr("class", "nodes")
        .selectAll("g")
        .data(graphData.nodes)
        .enter().append("g")
        .call(d3.drag()
            .on("start", dragstarted)
            .on("drag", dragged)
            .on("end", dragended));

    const colorScale = d3.scaleOrdinal()
        .domain(["concept", "method", "finding", "author", "dataset"])
        .range(["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899"]);

    node.append("circle")
        .attr("r", 12)
        .attr("fill", d => colorScale(d.type || "concept"))
        .attr("stroke", "#ffffff")
        .attr("stroke-width", 1.5);

    node.append("text")
        .attr("dx", 15)
        .attr("dy", ".35em")
        .text(d => d.label);

    node.append("title")
        .text(d => `${d.label} (${d.type})`);

    simulation.on("tick", () => {
        link
            .attr("x1", d => d.source.x)
            .attr("y1", d => d.source.y)
            .attr("x2", d => d.target.x)
            .attr("y2", d => d.target.y);

        edgeLabels
            .attr("x", d => (d.source.x + d.target.x) / 2)
            .attr("y", d => (d.source.y + d.target.y) / 2 - 5);

        node.attr("transform", d => `translate(${d.x},${d.y})`);
    });

    function dragstarted(event, d) {
        if (!event.active) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
    }

    function dragged(event, d) {
        d.fx = event.x;
        d.fy = event.y;
    }

    function dragended(event, d) {
        if (!event.active) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
    }
}

loadGraph();
