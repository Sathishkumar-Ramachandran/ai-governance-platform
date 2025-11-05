import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { Layers3, Gauge, TrendingUp, Zap, MessageCircle, RefreshCw, Loader2, Maximize2, Minimize2, ChevronDown, ChevronUp } from 'lucide-react';
import './styles.css';
// --- Global Constants & Utilities ---

// NOTE: In the Canvas environment, the API key is automatically injected if the key is empty.
const API_KEY = "AIzaSyA3y__DmNks28_sWujvZlgRRVy98d_JdS0"; 
const API_URL = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key=${API_KEY}`;

// Simulated Dataset (replacing citizen_services.csv)
const initialData = [
    { service: "Water Supply Management", department: "Public Works", open_requests: 1250, avg_sla_hours: 48, risk_score: 0.85, impact_score: 0.9, equity_weight: 0.7, sentiment_alert: 0.9, duplicate_prob: 0.1 },
    { service: "Road Maintenance Permits", department: "Infrastructure", open_requests: 520, avg_sla_hours: 96, risk_score: 0.60, impact_score: 0.5, equity_weight: 0.5, sentiment_alert: 0.3, duplicate_prob: 0.25 },
    { service: "Property Tax Collection", department: "Finance", open_requests: 300, avg_sla_hours: 24, risk_score: 0.35, impact_score: 0.7, equity_weight: 0.9, sentiment_alert: 0.1, duplicate_prob: 0.05 },
    { service: "Healthcare Services Portal", department: "Health", open_requests: 980, avg_sla_hours: 120, risk_score: 0.95, impact_score: 0.95, equity_weight: 0.8, sentiment_alert: 0.8, duplicate_prob: 0.15 },
    { service: "Public Transport Grievances", department: "Transport", open_requests: 700, avg_sla_hours: 72, risk_score: 0.75, impact_score: 0.6, equity_weight: 0.6, sentiment_alert: 0.6, duplicate_prob: 0.1 },
    { service: "Solid Waste Management", department: "Environment", open_requests: 1500, avg_sla_hours: 60, risk_score: 0.80, impact_score: 0.8, equity_weight: 0.75, sentiment_alert: 0.7, duplicate_prob: 0.08 },
    { service: "E-Governance Registration", department: "IT", open_requests: 400, avg_sla_hours: 36, risk_score: 0.45, impact_score: 0.4, equity_weight: 0.55, sentiment_alert: 0.2, duplicate_prob: 0.0 },
    { service: "Urban Planning & Zoning", department: "Planning", open_requests: 100, avg_sla_hours: 168, risk_score: 0.25, impact_score: 0.3, equity_weight: 0.3, sentiment_alert: 0.0, duplicate_prob: 0.02 },
];

const MAX_SLA = 168; // Max observed SLA in hours

/**
 * Utility function to perform fetch with exponential backoff for resilience.
 * @param {string} url - API endpoint URL.
 * @param {object} options - Fetch options (method, headers, body).
 * @param {number} maxRetries - Maximum number of retries.
 * @returns {Promise<Response>} - The successful response object.
 */
const retryWithExponentialBackoff = async (url, options, maxRetries = 5) => {
    for (let attempt = 0; attempt < maxRetries; attempt++) {
        try {
            const response = await fetch(url, options);
            if (response.ok) {
                return response;
            } else if (response.status === 429 && attempt < maxRetries - 1) {
                // Rate limit (429) received, wait and retry.
                const delay = Math.pow(2, attempt) * 1000 + Math.random() * 1000;
                console.warn(`Rate limit hit (429). Retrying in ${Math.round(delay / 1000)}s...`);
                await new Promise(resolve => setTimeout(resolve, delay));
            } else {
                // Other HTTP error, or max retries reached.
                throw new Error(`API call failed with status ${response.status}: ${await response.text()}`);
            }
        } catch (error) {
            if (attempt === maxRetries - 1) {
                console.error("Max retries reached. Failing request.", error);
                throw error;
            }
            // Network error, wait and retry.
            const delay = Math.pow(2, attempt) * 1000 + Math.random() * 1000;
            console.warn(`Request failed. Retrying in ${Math.round(delay / 1000)}s...`, error.message);
            await new Promise(resolve => setTimeout(resolve, delay));
        }
    }
    throw new Error("Failed to get a response after multiple retries.");
};


// --- Data Processing & ML Simulation Logic (Ported from Flask) ---

/**
 * Simulates the ML model for risk prediction.
 */
const predictRisk = ({ open_requests, avg_sla_hours, risk_score, impact_score }) => {
    // Normalize inputs based on assumed maximums
    const N_REQ = open_requests / 1500;
    const N_SLA = avg_sla_hours / MAX_SLA;

    // Simulated classification boundary (higher score means higher risk)
    const classificationScore = (0.4 * N_REQ) + (0.3 * N_SLA) + (0.2 * risk_score) + (0.1 * impact_score);

    return classificationScore > 0.6 ? "High" : "Low";
};

/**
 * Computes the enhanced Priority Score (Ported from Flask /prioritize).
 */
const computePriorityScore = (d) => {
    const priority = (
        0.35 * d.risk_score +
        0.25 * d.impact_score +
        0.2 * (1 - d.sla_ratio) +
        0.1 * d.equity_weight +
        0.1 * d.sentiment_alert -
        0.15 * d.duplicate_prob
    );
    return Math.max(0, Math.min(parseFloat(priority.toFixed(2)), 1));
};

/**
 * Computes the simplified priority score for initial dashboard data.
 */
const computeDashboardPriority = (item) => {
    const sla_factor = (1 - item.avg_sla_hours / (MAX_SLA + 1));
    const priority = (
        0.35 * item.risk_score +
        0.25 * item.impact_score +
        0.2 * sla_factor
    );
    return parseFloat(priority.toFixed(2));
};

/**
 * Calculates department-level KPIs.
 */
const computeKpis = (data) => {
    const departmentMap = data.reduce((acc, item) => {
        const priority = computeDashboardPriority(item);
        if (!acc[item.department]) {
            acc[item.department] = {
                service: item.department,
                open_requests: 0,
                risk_score_sum: 0,
                impact_score_sum: 0,
                priority_score_sum: 0,
                count: 0
            };
        }
        acc[item.department].open_requests += item.open_requests;
        acc[item.department].risk_score_sum += item.risk_score;
        acc[item.department].impact_score_sum += item.impact_score;
        acc[item.department].priority_score_sum += priority;
        acc[item.department].count += 1;
        return acc;
    }, {});

    return Object.values(departmentMap).map(dept => ({
        department: dept.service,
        open_requests: dept.open_requests,
        avg_risk_score: parseFloat((dept.risk_score_sum / dept.count).toFixed(2)),
        avg_impact_score: parseFloat((dept.impact_score_sum / dept.count).toFixed(2)),
        avg_priority_score: parseFloat((dept.priority_score_sum / dept.count).toFixed(2)),
    }));
};

// --- React Components ---

/**
 * Converts text containing markdown bullet points (like '•' or '*') into a JSX list.
 */
const MarkdownList = ({ content }) => {
    if (!content) return null;
    const lines = content.split('\n');
    let currentDepartment = '';
    const output = [];

    lines.forEach((line, index) => {
        const trimmedLine = line.trim();
        // Check for department headers (usually start with a capital letter and end with :)
        if (trimmedLine && !trimmedLine.startsWith('•') && !trimmedLine.startsWith('*')) {
            if (currentDepartment && index !== 0) {
                output.push(<hr key={`hr-${index}`} className="my-3 border-gray-200" />);
            }
            currentDepartment = trimmedLine.replace(/:$/, '');
            output.push(<h4 key={`dept-${index}`} className="text-xl font-bold text-indigo-700 mt-4 mb-2">{currentDepartment}</h4>);
        } else if (trimmedLine.startsWith('•') || trimmedLine.startsWith('*')) {
            // Bullet point
            const itemText = trimmedLine.replace(/^[\s•*]+/, '').trim();
            output.push(<li key={`item-${index}`} className="list-disc ml-6 text-gray-700 mb-1">{itemText}</li>);
        }
    });

    return <ul className="space-y-2">{output}</ul>;
};

/**
 * The new Agentic AI Alert System component.
 */
const AgenticSystem = () => {
    const [selectedService, setSelectedService] = useState(initialData[0].service);
    const [alertStatus, setAlertStatus] = useState('Select a service and run the scan.');
    const [isScanning, setIsScanning] = useState(false);
    const [emailContent, setEmailContent] = useState(null);

    const serviceOptions = useMemo(() => initialData.map(d => ({ name: d.service, data: d })), []);
    const RISK_THRESHOLD = 0.7; // Agentic system critical threshold

    const callGeminiForMitigation = async (service) => {
        const systemInstruction = `You are the Agentic AI Mitigation Planner for the Maharashtra Government. Your task is to analyze high-risk service data and generate a professional, actionable, and prioritized mitigation plan in the format of a formal email body.`;

        const userQuery = `The service '${service.service}' managed by the ${service.department} department has triggered an urgent alert. Key metrics:
- Risk Score (High): ${service.risk_score}
- Open Requests: ${service.open_requests}
- Average SLA: ${service.avg_sla_hours} hours
- Impact Score: ${service.impact_score}

Draft the body of an urgent internal email. The email must include:
1. An acknowledgement of the high-risk score.
2. A **Prioritized List** of 3-4 specific, actionable recommendations (e.g., reallocate staff, automate ticket routing, extend SLA temporarily, launch a public awareness campaign). Use numbered points for the recommendations.
3. A concluding statement requesting immediate confirmation of receipt and action plan outline.
Do not include the email header (To, Subject). Start directly with 'Dear Team,'`;

        const payload = {
            contents: [{ parts: [{ text: userQuery }] }],
            systemInstruction: { parts: [{ text: systemInstruction }] },
        };

        try {
            const response = await retryWithExponentialBackoff(API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const result = await response.json();
            return result.candidates?.[0]?.content?.parts?.[0]?.text || "AI failed to generate a mitigation plan.";
        } catch (e) {
            console.error("Agentic AI Mitigation Error:", e);
            return `Error: Could not generate AI mitigation plan due to API error: ${e.message}`;
        }
    };

    const runAgenticScan = useCallback(async () => {
        setIsScanning(true);
        setAlertStatus('Analyzing service metrics...');
        setEmailContent(null);

        const service = initialData.find(d => d.service === selectedService);
        if (!service) {
            setAlertStatus('Error: Service not found.');
            setIsScanning(false);
            return;
        }

        const department = service.department;
        // Simulated recipient email
        const recipientEmail = `${department.toLowerCase().replace(/[^a-z]/g, '')}@maharashtra.gov.in`;

        if (service.risk_score > RISK_THRESHOLD) {
            setAlertStatus(`HIGH RISK DETECTED (${service.risk_score}). Generating mitigation plan...`);
            
            const mitigationPlan = await callGeminiForMitigation(service);

            setEmailContent({
                recipient: recipientEmail,
                subject: `🚨 URGENT AI ALERT: High Risk Detected in ${service.service}`,
                body: mitigationPlan,
                serviceName: service.service,
                riskScore: service.risk_score
            });

            setAlertStatus(`✅ URGENT ALERT SENT to ${department} (${recipientEmail}). Check below for the generated mitigation plan.`);

        } else {
            setAlertStatus(`✅ Risk is Low (${service.risk_score}). No urgent action required.`);
            setEmailContent({
                recipient: 'No Email Sent',
                subject: `Service Health Check: ${service.service} is green.`,
                body: `Dear Team, The risk score for ${service.service} is ${service.risk_score}, which is below the critical threshold of ${RISK_THRESHOLD}. Continue monitoring but no urgent intervention is necessary at this time.`,
                serviceName: service.service,
                riskScore: service.risk_score
            });
        }
        setIsScanning(false);
    }, [selectedService]);


    return (
        <FunctionCard
            title="Agentic AI Alert & Mitigation"
            description="Simulates an autonomous system detecting high-risk services, generating mitigation plans via AI, and sending an alert."
            icon={Zap}
            onSubmit={runAgenticScan}
            submitLabel={isScanning ? 'Scanning...' : 'Run Agentic Scan'}
            isDisabled={isScanning}
            result={alertStatus}
            resultName="System Status"
            resultColor={alertStatus.includes('HIGH RISK DETECTED') ? 'text-red-600 bg-red-100' : alertStatus.includes('✅') ? 'text-green-600 bg-green-100' : 'text-gray-600 bg-gray-100'}
        >
            <div className="flex flex-col space-y-1">
                <label className="text-sm font-medium text-gray-700">Select Service to Scan</label>
                <select
                    value={selectedService}
                    onChange={(e) => setSelectedService(e.target.value)}
                    className="w-full px-3 py-2 border border-gray-300 rounded-lg shadow-sm focus:ring-indigo-500 focus:border-indigo-500"
                    disabled={isScanning}
                >
                    {serviceOptions.map(opt => (
                        <option key={opt.name} value={opt.name}>
                            {opt.name} (Risk: {opt.data.risk_score})
                        </option>
                    ))}
                </select>
            </div>

            {emailContent && (
                <div className="mt-4 p-4 border border-yellow-400 rounded-lg bg-yellow-50 overflow-auto max-h-96 shadow-inner">
                    <h4 className="text-lg font-bold text-yellow-800 mb-3">Simulated Alert Email Content</h4>
                    <p className="text-xs mb-1"><span className="font-bold">TO:</span> {emailContent.recipient}</p>
                    <p className="text-xs mb-2"><span className="font-bold">SUBJECT:</span> {emailContent.subject}</p>
                    <hr className="my-2 border-yellow-200" />
                    <div className="text-sm text-gray-800 whitespace-pre-wrap mt-2">{emailContent.body}</div>
                </div>
            )}
        </FunctionCard>
    );
}

// --- App State & Main Component ---

const App = () => {
    const [activeTab, setActiveTab] = useState('dashboard');
    const [insights, setInsights] = useState('Click "Generate AI Insights" to get governance recommendations.');
    const [isLoadingInsights, setIsLoadingInsights] = useState(false);
    const [chatHistory, setChatHistory] = useState([]);
    const [chatInput, setChatInput] = useState('');
    const [isChatLoading, setIsChatLoading] = useState(false);
    const [predictionInputs, setPredictionInputs] = useState({
        open_requests: 1200,
        avg_sla_hours: 72,
        risk_score: 0.8,
        impact_score: 0.9,
    });
    const [predictionResult, setPredictionResult] = useState(null);
    const [prioritizationInputs, setPrioritizationInputs] = useState({
        risk_score: 0.8,
        impact_score: 0.9,
        sla_ratio: 0.5, // 1 - (avg_sla / max_sla)
        equity_weight: 0.7,
        sentiment_alert: 0.9,
        duplicate_prob: 0.1,
    });
    const [priorityScore, setPriorityScore] = useState(null);

    const kpiData = useMemo(() => computeKpis(initialData), []);

    // --- Gemini Fetch Functions ---

    /**
     * Calls Gemini to generate actionable insights for the dashboard.
     */
    const generateInsights = useCallback(async () => {
        setIsLoadingInsights(true);
        setInsights('Generating real-time AI governance insights...');

        // Truncate data for the prompt
        const summaryText = kpiData.slice(0, 5).map(d =>
            `Department: ${d.department}, Requests: ${d.open_requests}, Avg Risk: ${d.avg_risk_score}, Avg Priority: ${d.avg_priority_score}`
        ).join('\n');

        const systemInstruction = "You are an AI Governance Advisor for the Maharashtra Government. Analyze the provided KPI data and offer actionable, structured recommendations. Respond in a clean, professional format.";
        const userQuery = `Based on this department data (showing Open Requests, Avg Risk, and Avg Priority): \n${summaryText}\n\nGenerate structured insights grouped by department. Each department section should start with its name and include 3–5 specific, actionable bullet points (use '•' as the bullet character). Focus on high-risk/high-request areas.`;

        const payload = {
            contents: [{ parts: [{ text: userQuery }] }],
            systemInstruction: { parts: [{ text: systemInstruction }] },
        };

        try {
            const response = await retryWithExponentialBackoff(API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const result = await response.json();
            const generatedText = result.candidates?.[0]?.content?.parts?.[0]?.text;

            if (generatedText) {
                setInsights(generatedText.trim());
            } else {
                setInsights('⚠️ Failed to extract insights from the AI response structure.');
            }
        } catch (e) {
            console.error("Gemini Insights Error:", e);
            setInsights(`⚠️ Error generating AI insights: ${e.message}`);
        } finally {
            setIsLoadingInsights(false);
        }
    }, [kpiData]);

    /**
     * Calls Gemini for the Chatbot response.
     */
    const handleChatSubmit = async (e) => {
        e.preventDefault();
        const query = chatInput.trim();
        if (!query) return;

        setChatHistory(prev => [...prev, { role: 'user', text: query }]);
        setChatInput('');
        setIsChatLoading(true);

        // Provide a limited context of the services data to the model
        const contextData = initialData.slice(0, 4).map(d =>
            `${d.service} (${d.department}) has ${d.open_requests} requests, Avg SLA: ${d.avg_sla_hours}hrs, Risk: ${d.risk_score}.`
        ).join('\n');

        const systemInstruction = "You are an official, helpful, factual, and friendly AI assistant for the Government of Maharashtra. Always provide concise and official-sounding responses.";
        const userQuery = `Citizen Query: "${query}". Use this context data about services for reference: ${contextData}`;

        const payload = {
            contents: [{ parts: [{ text: userQuery }] }],
            systemInstruction: { parts: [{ text: systemInstruction }] },
        };

        try {
            const response = await retryWithExponentialBackoff(API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const result = await response.json();
            const replyText = result.candidates?.[0]?.content?.parts?.[0]?.text;

            if (replyText) {
                setChatHistory(prev => [...prev, { role: 'model', text: replyText.trim() }]);
            } else {
                setChatHistory(prev => [...prev, { role: 'model', text: "⚠️ I encountered an error and could not generate a reply." }]);
            }
        } catch (e) {
            console.error("Gemini Chatbot Error:", e);
            setChatHistory(prev => [...prev, { role: 'model', text: `Error: ${e.message}` }]);
        } finally {
            setIsChatLoading(false);
        }
    };


    // --- Prediction & Prioritization Handlers ---

    const handlePredictChange = (e) => {
        const { name, value } = e.target;
        setPredictionInputs(prev => ({
            ...prev,
            [name]: name === 'open_requests' || name === 'avg_sla_hours' ? parseInt(value) || 0 : parseFloat(value) || 0,
        }));
        setPredictionResult(null); // Clear result on change
    };

    const handlePredictSubmit = () => {
        const result = predictRisk(predictionInputs);
        setPredictionResult(result);
    };

    const handlePrioritizeChange = (e) => {
        const { name, value } = e.target;
        setPrioritizationInputs(prev => ({
            ...prev,
            [name]: parseFloat(value) || 0,
        }));
        setPriorityScore(null); // Clear result on change
    };

    const handlePrioritizeSubmit = () => {
        const score = computePriorityScore(prioritizationInputs);
        setPriorityScore(score);
    };

    // --- Tab Content Components ---

    const DashboardTab = () => (
        <div className="p-6 space-y-8">
            {/* KPI Summary Grid */}
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                <KpiCard
                    title="Total Open Requests"
                    value={kpiData.reduce((acc, d) => acc + d.open_requests, 0).toLocaleString()}
                    icon={Layers3}
                    color="bg-indigo-500"
                />
                <KpiCard
                    title="Avg. Priority Score"
                    value={(kpiData.reduce((acc, d) => acc + d.avg_priority_score, 0) / kpiData.length).toFixed(2)}
                    icon={TrendingUp}
                    color="bg-green-500"
                />
                <KpiCard
                    title="Avg. Risk Score"
                    value={(kpiData.reduce((acc, d) => acc + d.avg_risk_score, 0) / kpiData.length).toFixed(2)}
                    icon={Gauge}
                    color="bg-red-500"
                />
                <KpiCard
                    title="High Risk Services"
                    value={initialData.filter(d => d.risk_score > 0.8).length}
                    icon={Zap}
                    color="bg-yellow-500"
                />
            </div>

            {/* AI Insights and Department Data */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* AI Insights Panel */}
                <div className="lg:col-span-2 bg-white/95 p-6 rounded-xl shadow-2xl border border-indigo-100">
                    <div className="flex justify-between items-center mb-4">
                        <h3 className="text-2xl font-semibold text-indigo-700">
                            AI Governance Insights
                        </h3>
                        <button
                            onClick={generateInsights}
                            disabled={isLoadingInsights}
                            className={`flex items-center space-x-2 px-4 py-2 text-sm rounded-lg font-medium transition duration-300 ${
                                isLoadingInsights
                                    ? 'bg-gray-300 text-gray-600 cursor-not-allowed'
                                    : 'bg-indigo-600 text-white hover:bg-indigo-700 shadow-md'
                            }`}
                        >
                            {isLoadingInsights ? (
                                <Loader2 className="w-4 h-4 animate-spin" />
                            ) : (
                                <RefreshCw className="w-4 h-4" />
                            )}
                            <span>{isLoadingInsights ? 'Generating...' : 'Generate AI Insights'}</span>
                        </button>
                    </div>
                    <div className="prose max-w-none text-gray-700 bg-gray-50 p-4 rounded-lg border">
                        {isLoadingInsights && <p className="italic text-gray-500">The AI is analyzing the data to provide actionable advice on prioritizing service improvements and resource allocation...</p>}
                        {!isLoadingInsights && <MarkdownList content={insights} />}
                    </div>
                </div>

                {/* Department Summary Table */}
                <div className="lg:col-span-1 bg-white/95 p-6 rounded-xl shadow-2xl border border-indigo-100">
                    <h3 className="text-xl font-semibold text-indigo-700 mb-4">Department Summary</h3>
                    <div className="overflow-x-auto">
                        <table className="min-w-full divide-y divide-indigo-200">
                            <thead className="bg-indigo-50">
                                <tr>
                                    <th className="px-3 py-2 text-left text-xs font-medium text-indigo-600 uppercase tracking-wider">Dept</th>
                                    <th className="px-3 py-2 text-right text-xs font-medium text-indigo-600 uppercase tracking-wider">Reqs</th>
                                    <th className="px-3 py-2 text-right text-xs font-medium text-indigo-600 uppercase tracking-wider">Prt. Score</th>
                                </tr>
                            </thead>
                            <tbody className="bg-white divide-y divide-gray-200">
                                {kpiData
                                    .sort((a, b) => b.avg_priority_score - a.avg_priority_score)
                                    .map((d, index) => (
                                    <tr key={index} className="hover:bg-indigo-50 transition duration-150">
                                        <td className="px-3 py-2 whitespace-nowrap text-sm font-medium text-gray-900">{d.department}</td>
                                        <td className="px-3 py-2 whitespace-nowrap text-sm text-right text-gray-700">{d.open_requests.toLocaleString()}</td>
                                        <td className="px-3 py-2 whitespace-nowrap text-sm text-right font-bold" style={{ color: d.avg_priority_score > 0.7 ? '#ef4444' : d.avg_priority_score > 0.5 ? '#f59e0b' : '#10b981' }}>
                                            {d.avg_priority_score}
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    );

    const PredictPrioritizeTab = () => (
        <div className="p-6 space-y-8 grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Risk Prediction Card (Column 1) */}
            <FunctionCard
                title="Service Delay Risk Prediction"
                description="Predict the likelihood of a service request being delayed based on current metrics (Simulated ML Model)."
                icon={Maximize2}
                onSubmit={handlePredictSubmit}
                submitLabel="Predict Risk"
                result={predictionResult}
                resultName="Delay Risk"
                resultColor={predictionResult === 'High' ? 'text-red-600 bg-red-100' : 'text-green-600 bg-green-100'}
            >
                <NumberInput
                    label="Open Requests (Volume)"
                    name="open_requests"
                    value={predictionInputs.open_requests}
                    onChange={handlePredictChange}
                    min={0}
                    max={5000}
                />
                <NumberInput
                    label="Avg SLA (Hours)"
                    name="avg_sla_hours"
                    value={predictionInputs.avg_sla_hours}
                    onChange={handlePredictChange}
                    min={1}
                    max={168}
                />
                <NumberInput
                    label="Current Risk Score (0-1)"
                    name="risk_score"
                    value={predictionInputs.risk_score}
                    onChange={handlePredictChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="Impact Score (0-1)"
                    name="impact_score"
                    value={predictionInputs.impact_score}
                    onChange={handlePredictChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
            </FunctionCard>

            {/* Prioritization Score Card (Column 2) */}
            <FunctionCard
                title="Enhanced Priority Score Calculation"
                description="Calculate the comprehensive priority score using governance factors (Ported Formula)."
                icon={Minimize2}
                onSubmit={handlePrioritizeSubmit}
                submitLabel="Calculate Priority"
                result={priorityScore !== null ? priorityScore : null}
                resultName="Priority Score"
                resultColor={priorityScore > 0.7 ? 'text-red-600 bg-red-100' : priorityScore > 0.5 ? 'text-yellow-600 bg-yellow-100' : 'text-green-600 bg-green-100'}
            >
                <NumberInput
                    label="Risk Score (0-1) - 35%"
                    name="risk_score"
                    value={prioritizationInputs.risk_score}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="Impact Score (0-1) - 25%"
                    name="impact_score"
                    value={prioritizationInputs.impact_score}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="SLA Adherence Ratio (0-1) - 20%"
                    name="sla_ratio"
                    value={prioritizationInputs.sla_ratio}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="Equity Weight (0-1) - 10%"
                    name="equity_weight"
                    value={prioritizationInputs.equity_weight}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="Sentiment Alert (0-1) - 10%"
                    name="sentiment_alert"
                    value={prioritizationInputs.sentiment_alert}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
                <NumberInput
                    label="Duplicate Probability (0-1) - (15%)"
                    name="duplicate_prob"
                    value={prioritizationInputs.duplicate_prob}
                    onChange={handlePrioritizeChange}
                    step={0.01}
                    min={0}
                    max={1}
                />
            </FunctionCard>
            
            {/* Agentic AI System (Column 3) */}
            <AgenticSystem />

        </div>
    );

    const ChatbotTab = () => (
        <div className="p-6">
            <div className="max-w-4xl mx-auto bg-white/95 rounded-xl shadow-2xl border border-indigo-100 flex flex-col h-[70vh]">
                <div className="p-4 bg-indigo-600 text-white rounded-t-xl">
                    <h3 className="text-xl font-semibold flex items-center">
                        <MessageCircle className="w-5 h-5 mr-2" /> Citizen AI Assistant
                    </h3>
                    <p className="text-sm opacity-90">Ask questions about government services, risks, or priorities in Maharashtra.</p>
                </div>

                {/* Chat Display */}
                <div className="flex-1 overflow-y-auto p-4 space-y-4 custom-scrollbar">
                    {chatHistory.length === 0 && (
                        <div className="text-center p-10 text-gray-500 italic">
                            Start the conversation! Try asking: "Which service has the highest risk score?"
                        </div>
                    )}
                    {chatHistory.map((msg, index) => (
                        <div
                            key={index}
                            className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                        >
                            <div className={`max-w-xl px-4 py-2 rounded-xl shadow-md ${
                                msg.role === 'user'
                                    ? 'bg-indigo-500 text-white rounded-br-none'
                                    : 'bg-gray-100 text-gray-800 rounded-tl-none border border-gray-200'
                            }`}>
                                <p className="whitespace-pre-wrap">{msg.text}</p>
                            </div>
                        </div>
                    ))}
                    {isChatLoading && (
                        <div className="flex justify-start">
                            <div className="max-w-md px-4 py-2 rounded-xl bg-gray-100 text-gray-800 rounded-tl-none border border-gray-200 flex items-center space-x-2">
                                <Loader2 className="w-4 h-4 animate-spin text-indigo-500" />
                                <span>AI is typing...</span>
                            </div>
                        </div>
                    )}
                </div>

                {/* Chat Input */}
                <form onSubmit={handleChatSubmit} className="p-4 border-t bg-gray-50 flex space-x-3 rounded-b-xl">
                    <input
                        type="text"
                        value={chatInput}
                        onChange={(e) => setChatInput(e.target.value)}
                        placeholder="Type your query..."
                        className="flex-1 px-4 py-2 border border-gray-300 rounded-lg focus:ring-indigo-500 focus:border-indigo-500 transition duration-150"
                        disabled={isChatLoading}
                    />
                    <button
                        type="submit"
                        disabled={isChatLoading || !chatInput.trim()}
                        className={`px-6 py-2 rounded-lg font-semibold transition duration-300 ${
                            isChatLoading || !chatInput.trim()
                                ? 'bg-gray-400 cursor-not-allowed'
                                : 'bg-indigo-600 text-white hover:bg-indigo-700 shadow-lg'
                        }`}
                    >
                        Send
                    </button>
                </form>
            </div>
        </div>
    );

    // --- Tab Rendering Logic ---

    const renderTabContent = () => {
        switch (activeTab) {
            case 'dashboard':
                return <DashboardTab />;
            case 'predict_prioritize':
                return <PredictPrioritizeTab />;
            case 'chatbot':
                return <ChatbotTab />;
            default:
                return <DashboardTab />;
        }
    };

    return (
        <div 
            className="min-h-screen font-sans relative"
            style={{
                // FIX: Switched to a more robust placeholder image URL that provides a dark, blurry city/architecture theme.
                backgroundImage: `url('https://picsum.photos/1920/1080?grayscale&blur=2&random=1')`,
                backgroundSize: 'cover',
                backgroundPosition: 'center',
                backgroundAttachment: 'fixed',
            }}
        >
            {/* Dark Overlay for contrast */}
            <div className="absolute inset-0 bg-indigo-900 opacity-70 z-0"></div>

            <header className="relative z-10 bg-indigo-900/80">
                <div className="max-w-7xl mx-auto px-4 py-4">
                    <h1 className="text-3xl font-bold text-white">
                        Maharashtra AI Governance Platform
                    </h1>
                </div>
            </header>

            <main className="max-w-7xl mx-auto px-4 py-6 relative z-10">
                {/* Tab Navigation */}
                <div className="flex border-b border-indigo-200 mb-6 bg-white/95 rounded-xl shadow-2xl p-2">
                    <TabButton
                        tabId="dashboard"
                        activeTab={activeTab}
                        setActiveTab={setActiveTab}
                        label="AI Dashboard"
                        icon={Layers3}
                    />
                    <TabButton
                        tabId="predict_prioritize"
                        activeTab={activeTab}
                        setActiveTab={setActiveTab}
                        label="Risk & Priority Models"
                        icon={Gauge}
                    />
                    <TabButton
                        tabId="chatbot"
                        activeTab={activeTab}
                        setActiveTab={setActiveTab}
                        label="Citizen Chatbot Interface"
                        icon={MessageCircle}
                    />
                </div>

                {/* Content */}
                {renderTabContent()}
            </main>
        </div>
    );
};

// --- Helper Components ---

const TabButton = ({ tabId, activeTab, setActiveTab, label, icon: Icon }) => {
    const isActive = activeTab === tabId;
    return (
        <button
            onClick={() => setActiveTab(tabId)}
            className={`flex items-center space-x-2 px-6 py-3 text-sm font-semibold rounded-lg transition duration-300 ${
                isActive
                    ? 'bg-indigo-600 text-white shadow-lg'
                    : 'text-indigo-700 hover:bg-indigo-100'
            }`}
        >
            <Icon className="w-5 h-5" />
            <span>{label}</span>
        </button>
    );
};

const KpiCard = ({ title, value, icon: Icon, color }) => (
    <div className={`p-5 rounded-xl shadow-lg ${color} text-white transform hover:scale-[1.02] transition duration-300`}>
        <div className="flex items-center justify-between">
            <p className="text-lg font-medium opacity-90">{title}</p>
            <Icon className="w-8 h-8 opacity-80" />
        </div>
        <div className="mt-1">
            <h2 className="text-3xl font-extrabold">{value}</h2>
        </div>
    </div>
);

const NumberInput = ({ label, name, value, onChange, step = 1, min = 0, max }) => (
    <div className="flex flex-col space-y-1">
        <label htmlFor={name} className="text-sm font-medium text-gray-700">{label}</label>
        <div className="relative">
            <input
                type="number"
                id={name}
                name={name}
                value={value}
                onChange={onChange}
                step={step}
                min={min}
                max={max}
                className="w-full px-3 py-2 border border-gray-300 rounded-lg shadow-sm focus:ring-indigo-500 focus:border-indigo-500"
            />
        </div>
    </div>
);

const FunctionCard = ({ title, description, icon: Icon, children, onSubmit, submitLabel = 'Calculate', isDisabled = false, result, resultName, resultColor }) => (
    <div className="bg-white/95 p-6 rounded-xl shadow-2xl border border-indigo-100 h-full flex flex-col">
        <div className="flex items-center space-x-3 mb-4 border-b pb-3">
            <Icon className="w-6 h-6 text-indigo-600" />
            <h3 className="text-xl font-semibold text-indigo-700">{title}</h3>
        </div>
        <p className="text-sm text-gray-500 mb-6 italic">{description}</p>

        <div className="space-y-4 flex-1">
            {children}
        </div>

        <div className="mt-6 pt-4 border-t">
            <button
                onClick={onSubmit}
                disabled={isDisabled}
                className={`w-full px-4 py-3 font-bold rounded-lg transition duration-300 shadow-md ${
                    isDisabled
                        ? 'bg-gray-400 cursor-not-allowed'
                        : 'bg-indigo-600 text-white hover:bg-indigo-700'
                }`}
            >
                {submitLabel}
            </button>
            {result !== null && (
                <div className={`mt-4 p-3 rounded-lg text-center font-bold ${resultColor}`}>
                    <p className="text-lg">
                        {resultName}: <span className="text-2xl">{result}</span>
                    </p>
                </div>
            )}
        </div>
    </div>
);

export default App;