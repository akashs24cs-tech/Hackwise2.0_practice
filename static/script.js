/**
 * AI Patient Symptom Checker - Frontend Logic
 * Manages chat history in localStorage, API calls, and UI updates
 */

const MAX_CHATS = 50;
const STORAGE_KEY = 'healthbot_chats';

// DOM Elements
const chatList = document.getElementById('chatList');
const chatMessages = document.getElementById('chatMessages');
const messageInput = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const newChatBtn = document.getElementById('newChatBtn');
const welcomeMessage = document.getElementById('welcomeMessage');
const typingIndicatorTemplate = document.getElementById('typingIndicatorTemplate');

// State
let activeChatId = null;
let chats = [];

// Initialize
function init() {
    loadChats();
    renderChatList();
    bindEvents();
}

// Load chats from localStorage
function loadChats() {
    try {
        const stored = localStorage.getItem(STORAGE_KEY);
        chats = stored ? JSON.parse(stored) : [];
    } catch (e) {
        console.error('Failed to load chats:', e);
        chats = [];
    }
}

// Save chats to localStorage
function saveChats() {
    // Enforce max 50 chats - remove oldest
    while (chats.length > MAX_CHATS) {
        chats.pop();
    }
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
    } catch (e) {
        console.error('Failed to save chats:', e);
    }
}

// Generate short title from first user message
function generateTitle(content) {
    const maxLen = 35;
    let title = content.trim();
    if (title.length > maxLen) {
        title = title.substring(0, maxLen) + '...';
    }
    return title || 'New chat';
}

// Generate unique chat ID
function generateChatId() {
    return 'chat_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
}

// Create new chat
function createNewChat() {
    activeChatId = null;
    clearChatWindow();
    renderChatList();
}

// Add message to current or new chat
function addMessage(role, content, isBotResponse = false) {
    const now = Date.now();
    
    if (!activeChatId) {
        const title = generateTitle(content);
        const newChat = {
            id: generateChatId(),
            title,
            messages: [{ role, content }],
            timestamp: Math.floor(now / 1000)
        };
        chats.unshift(newChat);
        activeChatId = newChat.id;
        saveChats();
        renderChatList();
    } else {
        const chat = chats.find(c => c.id === activeChatId);
        if (chat) {
            chat.messages.push({ role, content });
            if (role === 'user' && !isBotResponse) {
                chat.title = generateTitle(content);
            }
            saveChats();
            renderChatList();
        }
    }
}

// Append bot response to active chat
function appendBotResponse(content) {
    if (activeChatId) {
        const chat = chats.find(c => c.id === activeChatId);
        if (chat) {
            chat.messages.push({ role: 'bot', content });
            saveChats();
            renderChatList();
        }
    }
}

// Render chat list in sidebar
function renderChatList() {
    chatList.innerHTML = '';
    chats.forEach(chat => {
        const item = document.createElement('div');
        item.className = 'chat-item' + (chat.id === activeChatId ? ' active' : '');
        item.dataset.chatId = chat.id;
        item.innerHTML = `
            <span class="chat-item-title">${escapeHtml(chat.title)}</span>
            <button class="chat-delete-btn" data-chat-id="${chat.id}" aria-label="Delete chat">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="3 6 5 6 21 6"></polyline>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                    <line x1="10" y1="11" x2="10" y2="17"></line>
                    <line x1="14" y1="11" x2="14" y2="17"></line>
                </svg>
            </button>
        `;
        chatList.appendChild(item);
    });
}

// Load chat into window
function loadChat(chatId) {
    const chat = chats.find(c => c.id === chatId);
    if (!chat) return;
    
    activeChatId = chatId;
    clearChatWindow();
    
    chat.messages.forEach(msg => {
        appendMessageToDOM(msg.role, msg.content);
    });
    
    renderChatList();
    scrollToBottom();
}

// Clear chat window
function clearChatWindow() {
    welcomeMessage.style.display = 'block';
    const messages = chatMessages.querySelectorAll('.message');
    messages.forEach(m => m.remove());
}

// Append message element to DOM
function appendMessageToDOM(role, content) {
    welcomeMessage.style.display = 'none';
    
    const msgEl = document.createElement('div');
    msgEl.className = `message ${role}-message`;
    
    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    
    if (role === 'user') {
        bubble.textContent = content;
    } else {
        bubble.innerHTML = formatBotResponse(content);
    }
    
    msgEl.appendChild(bubble);
    chatMessages.appendChild(msgEl);
}

// Format bot response (condition, description, precautions, doctor)
// API returns: condition, description, precautions (array), doctor
function formatBotResponse(content) {
    if (typeof content === 'string') {
        try {
            content = JSON.parse(content);
        } catch {
            return `<p>${escapeHtml(content)}</p>`;
        }
    }

    if (typeof content !== 'object' || content === null) {
        return `<p>${escapeHtml(String(content))}</p>`;
    }

    let html = '';
    if (content.condition) {
        html += `<h3>Possible Condition: ${escapeHtml(content.condition)}</h3>`;
    }
    if (content.description) {
        html += `<p><strong>Description:</strong><br>${escapeHtml(content.description)}</p>`;
    }
    const precs = content['precautions'] || content.precaution;
    if (precs && Array.isArray(precs)) {
        html += '<p><strong>Precautions:</strong></p><ul>';
        precs.forEach(p => html += `<li>${escapeHtml(p)}</li>`);
        html += '</ul>';
    } else if (precs && typeof precs === 'string') {
        const arr = precs.split(';').map(s => s.trim()).filter(Boolean);
        html += '<p><strong>Precautions:</strong></p><ul>';
        arr.forEach(p => html += `<li>${escapeHtml(p)}</li>`);
        html += '</ul>';
    }
    if (content.doctor) {
        html += `<p><strong>Recommended Doctor:</strong> ${escapeHtml(content.doctor)}</p>`;
    }
    return html || '<p>No additional information available.</p>';
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Show typing indicator
function showTypingIndicator() {
    const clone = typingIndicatorTemplate.content.cloneNode(true);
    chatMessages.appendChild(clone);
    scrollToBottom();
}

// Remove typing indicator
function hideTypingIndicator() {
    const typing = chatMessages.querySelector('.typing-indicator');
    if (typing) typing.remove();
}

// Scroll to bottom
function scrollToBottom() {
    chatMessages.parentElement.scrollTop = chatMessages.parentElement.scrollHeight;
}

// Send message to API
async function sendMessage(text) {
    if (!text.trim()) return;
    
    const userContent = text.trim();
    messageInput.value = '';
    messageInput.style.height = 'auto';
    
    appendMessageToDOM('user', userContent);
    addMessage('user', userContent);
    scrollToBottom();
    
    sendBtn.disabled = true;
    showTypingIndicator();
    
    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: userContent })
        });
        
        const data = await response.json();
        hideTypingIndicator();
        
        const botContent = data.condition ? data : data.description || JSON.stringify(data);
        appendMessageToDOM('bot', botContent);
        appendBotResponse(botContent);
        scrollToBottom();
    } catch (err) {
        hideTypingIndicator();
        const errorMsg = {
            condition: 'Error',
            description: 'Unable to connect to the server. Please check your connection and try again.',
            precaution: ['Verify server is running', 'Check network connection'],
            doctor: 'General Physician'
        };
        appendMessageToDOM('bot', errorMsg);
        appendBotResponse(errorMsg);
        scrollToBottom();
    } finally {
        sendBtn.disabled = false;
    }
}

// Delete chat
function deleteChat(chatId) {
    const index = chats.findIndex(c => c.id === chatId);
    if (index === -1) return;
    
    chats.splice(index, 1);
    saveChats();
    
    if (activeChatId === chatId) {
        activeChatId = null;
        clearChatWindow();
    }
    
    renderChatList();
}

// Event bindings
function bindEvents() {
    sendBtn.addEventListener('click', () => sendMessage(messageInput.value));
    
    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage(messageInput.value);
        }
    });
    
    messageInput.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + 'px';
    });
    
    newChatBtn.addEventListener('click', createNewChat);
    
    chatList.addEventListener('click', (e) => {
        const chatItem = e.target.closest('.chat-item');
        const deleteBtn = e.target.closest('.chat-delete-btn');
        
        if (deleteBtn) {
            e.stopPropagation();
            deleteChat(deleteBtn.dataset.chatId);
        } else if (chatItem) {
            loadChat(chatItem.dataset.chatId);
        }
    });
}

// Run on load
document.addEventListener('DOMContentLoaded', init);
