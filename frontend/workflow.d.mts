export declare const MAX_UPLOAD_MB: number;
export declare const MAX_UPLOAD_BYTES: number;
export declare const MAX_VIDEO_DURATION_MIN: number;
export declare const MAX_VIDEO_DURATION_SEC: number;
export declare const UPLOAD_SIZE_LIMIT_MESSAGE: string;
export declare const DURATION_LIMIT_MESSAGE: string;
export declare const ANCHOR_OUTSIDE_MESSAGE: string;
export declare function isAnchorOutsideRange(anchor: unknown, startFrame: number, maxFrames: number): boolean;
export declare function workflowErrorMessage(error: unknown, fallback: string): string;
